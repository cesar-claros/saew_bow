"""Exploratory analysis: its measures, its tables on a synthetic manifest and its figures; run on the HPC."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from eeg_compare.data.config import PipelineConfig, PreprocessingConfig, SplitConfig
from eeg_compare.data.manifest import CorpusLayout, build_manifest
from eeg_compare.data.recordings import Recording, normalize_signal
from eeg_compare.eda import measures

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "explore_tuev.py"
SFREQ = 250.0


@pytest.fixture
def script() -> SimpleNamespace:
    return SimpleNamespace(**runpy.run_path(str(SCRIPT)))


def test_the_scale_is_that_of_the_pipeline() -> None:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 1001)) * np.array([[1.0], [2.0], [5.0], [3.0]]) + np.arange(4)[:, None]
    data[3] = 0.25
    center, scale = measures.robust_scale(data)
    assert center.shape == scale.shape == (4,) and scale[3] == 1e-12 and 0.8 < scale[0] < 1.2 and 4.0 < scale[2] < 6.0
    config = PreprocessingConfig(
        input_mode="bipolar", highpass_hz=None, notch_hz=(), normalization="mad", normalization_scope="recording"
    )
    assert np.allclose(normalize_signal(data.copy(), config), (data - center[:, None]) / scale[:, None])
    with pytest.raises(ValueError, match="nonempty"):
        measures.robust_scale(np.zeros((3, 0)))


def test_the_spectrum_finds_a_rhythm_the_line_and_a_loud_stretch() -> None:
    rng = np.random.default_rng(1)
    time = np.arange(int(120 * SFREQ)) / SFREQ
    noise = rng.standard_normal((4, time.size))
    data = noise.copy()
    data[1] += 3.0 * np.sin(2 * np.pi * 10.0 * time)
    data[2] += 3.0 * np.sin(2 * np.pi * 60.0 * time)
    data[3, : int(6 * SFREQ)] *= 20.0
    freqs, mean, median = measures.welch_spectra(data, SFREQ)
    assert freqs[1] - freqs[0] == pytest.approx(0.5) and mean.shape == median.shape == (4, freqs.size)
    assert freqs[int(np.argmax(median[1]))] == pytest.approx(10.0)
    found = measures.spectral_measures(freqs, mean, median)
    assert found["line_share"][2] > 0.5 > 0.2 > found["line_share"][0]
    assert found["rel_alpha"][1] > 0.8 and abs(found["slope"][0]) < 0.3, "white noise has a flat spectrum"
    assert found["burst_ratio"][3] > 3.0 and found["burst_ratio"][0] == pytest.approx(1.0, abs=0.15)
    relative = sum(found[f"rel_{name}"] for name in measures.BANDS)
    assert np.allclose(relative, 1.0), "the bands tile 1 to 45 Hz"
    quiet = measures.spectral_measures(freqs, np.zeros_like(mean), np.zeros_like(median))
    assert np.isnan(quiet["line_share"]).all() and np.isnan(quiet["slope"]).all()
    assert measures.band_power(freqs, np.ones(freqs.size), 1.0, 4.0) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="one piece"):
        measures.welch_spectra(data[:, :100], SFREQ)


def test_flat_time_and_amplitude_tails() -> None:
    rng = np.random.default_rng(2)
    data = rng.standard_normal((3, int(20 * SFREQ)))
    data[1, : int(10 * SFREQ)] = 0.5
    assert measures.flat_share(data, SFREQ).tolist() == [0.0, 0.5, 0.0]
    scaled = rng.standard_normal((2, 10_000))
    scaled[1, :100] = 60.0
    found = measures.amplitude_measures(scaled, clip=50.0)
    assert found["share_large"].tolist() == [0.0, 0.01] and found["share_at_clip"].tolist() == [0.0, 0.01]
    assert found["max_abs"][1] == 60.0 and found["kurtosis"][0] == pytest.approx(3.0, abs=0.3)
    assert found["kurtosis"][1] > 50.0


def test_segments_and_their_marks() -> None:
    data = np.ones((2, int(25 * SFREQ)))
    data[1, int(10 * SFREQ) : int(20 * SFREQ)] = -3.0
    rms, peak = measures.segment_measures(data, SFREQ)
    assert rms.shape == peak.shape == (2, 2), "the last 5 s are shorter than one segment"
    assert rms[:, 0].tolist() == [1.0, 1.0] and rms[1].tolist() == [1.0, 3.0] and peak[1, 1] == 3.0
    marks = measures.segment_marks(2, [(3.0, 4.0, 0), (9.5, 10.5, 2), (40.0, 41.0, 1)], 3)
    assert marks.tolist() == [[True, False, True], [False, False, True]]
    empty = measures.segment_measures(data[:, :100], SFREQ)
    assert empty[0].shape == (0, 2)


def _bump(samples: int, at: int, sigma: float) -> NDArray[np.float64]:
    return np.exp(-0.5 * ((np.arange(samples) - at) / sigma) ** 2)


def test_the_measures_of_a_planted_event() -> None:
    window = np.outer([0.0, 0.0, 10.0, 6.0, 0.0, -3.0], _bump(250, 60, 5.0))
    found = measures.event_measures(window, [2, 3], SFREQ)
    assert found["peak"] == pytest.approx(10.0) and found["peak_sign"] == 1.0 and found["peak_channel"] == 2.0
    assert found["peak_seconds"] == pytest.approx(60 / SFREQ)
    assert 0.040 <= found["half_width_seconds"] <= 0.052, "the full width at half height of sigma = 5 samples"
    assert found["extent"] == 2.0, "the channel at 30% of the peak does not count"
    assert found["rank1_share"] == pytest.approx(1.0) and found["range"] == pytest.approx(10.0)
    assert found["energy_second"] > found["energy_marked"] > 0
    turned = measures.event_measures(-window, [3], SFREQ)
    assert turned["peak"] == pytest.approx(6.0) and turned["peak_sign"] == -1.0 and turned["extent"] == 3.0
    mixed = window + np.outer([0.0, 5.0, 0.0, 0.0, 0.0, 0.0], _bump(250, 180, 9.0))
    assert measures.event_measures(mixed, [2, 3], SFREQ)["rank1_share"] < 0.95
    still = measures.event_measures(np.zeros((6, 250)), [2], SFREQ)
    assert still["peak"] == 0.0 and still["extent"] == 0.0 and np.isnan(still["rank1_share"])
    for marked in ([], [6]):
        with pytest.raises(ValueError, match="marked channels"):
            measures.event_measures(window, marked, SFREQ)


def test_the_gallery_draw_is_fixed_and_balanced_over_clusters() -> None:
    events = [(f"a{i}", "gped", "0") for i in range(10)] + [("b0", "gped", "1"), ("b1", "gped", "1")]
    events += [("c0", "gped", "2"), ("s0", "spsw", "0"), ("s1", "spsw", "3")]
    chosen = measures.sample_events(events, {"gped": 5, "spsw": 10}, seed=0)
    assert chosen == measures.sample_events(list(reversed(events)), {"gped": 5, "spsw": 10}, seed=0)
    gped = chosen[:5]
    assert (
        sum(name.startswith("a") for name in gped) == 2
        and {"c0"} < set(gped)
        and chosen[5:]
        in (
            ["s0", "s1"],
            ["s1", "s0"],
        )
    )
    assert sum(name.startswith("b") for name in gped) == 2, "one event of every cluster before a second one"
    assert measures.sample_events(events, {"spsw": 1}, seed=0) in (["s0"], ["s1"])
    assert measures.sample_events(events, {}, seed=0) == []


def test_the_gallery_draw_takes_distinct_stretches_first() -> None:
    seconds = {"p0": 0.0, "p1": 1.0, "p2": 2.0, "p3": 3.0, "p4": 20.0, "p5": 21.0}
    events = [(name, "pled", "0") for name in seconds]
    place = {name: ("r", at) for name, at in seconds.items()}
    chosen = measures.sample_events(events, {"pled": 4}, seed=0, place=place, min_gap=8.0)
    assert len(chosen) == len(set(chosen)) == 4
    assert abs(seconds[chosen[0]] - seconds[chosen[1]]) >= 8.0, "the two stretches of the run come first"
    assert measures.sample_events(events, {"pled": 4}, seed=0) == measures.sample_events(events, {"pled": 4}, 0, place)
    assert sorted(measures.sample_events(events, {"pled": 99}, seed=0, place=place, min_gap=8.0)) == sorted(seconds)
    other = {name: (name, at) for name, at in seconds.items()}
    spread = measures.sample_events(events, {"pled": 6}, seed=0, place=other, min_gap=8.0)
    assert spread == measures.sample_events(events, {"pled": 6}, seed=0), "the rule holds inside a recording only"


def test_event_rows_read_the_event_and_its_control(script: SimpleNamespace) -> None:
    model = 0.1 * np.random.default_rng(3).standard_normal((4, 3000))
    model[1, 800] = 50.0
    examples = [
        {
            "example_id": "event",
            "source_example_id": "event",
            "kind": "event",
            "label": "spsw",
            "recording_id": "r",
            "annotation_start_seconds": 3.0,
            "annotation_stop_seconds": 4.0,
            "start_sample": 250,
            "n_samples": 1250,
            "onset_offset_samples": 500.0,
        }
    ]
    examples.append({**examples[0], "example_id": "control", "kind": "displaced", "start_sample": 1500})
    examples.append({**examples[0], "example_id": "outside", "start_sample": 2500})
    examples.append({**examples[0], "example_id": "no channel", "source_example_id": "no channel"})
    rows = script.event_rows(model, examples, {"event": [1], "outside": [1]}, SFREQ, clip=50.0)
    assert [row["example_id"] for row in rows] == ["event", "control"], "an interval outside the recording has no row"
    event, control = rows
    assert event["peak"] == 50.0 and event["peak_seconds"] == pytest.approx(0.2) and event["onset_seconds"] == 3.0
    assert event["clip_share"] == pytest.approx(1 / 250) and event["context_samples"] == 1250
    assert event["energy_context"] > event["energy_marked"] > 2000.0
    assert control["source_example_id"] == "event" and control["kind"] == "displaced" and control["n_marked"] == 1
    assert control["peak"] < 1.0 and control["onset_seconds"] == 8.0 and control["clip_share"] == 0.0


def test_the_helpers_of_the_figures(script: SimpleNamespace) -> None:
    z = script.robust_z(np.array([0.0, 0.0, 0.0, 0.0, 10.0, np.nan]))
    assert z[4] == pytest.approx(2.5) and np.isnan(z[5]), "with a zero deviation the standard deviation is the unit"
    assert script.robust_z(np.ones(4)).tolist() == [0.0] * 4

    freqs = np.arange(0.0, 125.5, 0.5)
    base = np.tile(1.0 / np.clip(freqs, 0.5, None) ** 2, (3, 2, 1))
    base[1] *= 100.0
    base[2, :, (freqs >= 8) & (freqs < 13)] *= 30.0
    found = script.spectrum_summary(freqs, base)
    assert found["level"][1] - found["level"][0] == pytest.approx(20.0) and found["shape_distance"][1] < 1e-9
    assert found["shape_distance"][2] > 1.0 > found["shape_distance"][0]

    rows = []
    for index in range(40):
        row = {"recording_id": f"r{index // 4}", "cluster": index // 8, "channel": f"c{index % 4}"}
        row.update(
            {name: (0.0 if name == "flat_share" else 1.0 + 0.01 * (index % 5)) for name in script.QUALITY_COLUMNS}
        )
        rows.append(row)
    rows[7]["raw_scale"] *= 1000.0
    rows[9]["flat_share"] = 0.5
    rows[11]["line_share"] = 1e-9
    rows[13]["slope"] = -50.0
    flagged = script.channel_outliers(pl.DataFrame(rows))
    assert sorted((row["measure"], row["recording_id"], row["channel"]) for row in flagged) == [
        ("flat_share", "r2", "c1"),
        ("raw_scale", "r1", "c3"),
        ("slope", "r3", "c1"),
    ], "a low line share is not unusual"

    model = np.zeros((3, 500))
    model[2, 260] = -7.0
    trace, around = script.peak_aligned(model, [1, 2], 200, 250, 20)
    assert trace[260] == 7.0 and around is not None and around.size == 41 and around[20] == 7.0
    assert script.peak_aligned(model, [2], 200, 250, 300)[1] is None
    data = np.arange(200.0).reshape(2, 100)
    cut = script.snippet(data, 10, 5, 20)
    assert (
        cut.dtype == np.float32 and np.array_equal(cut, data[:, 5:30]) and script.snippet(data, 80, 5, 20) is not None
    )
    assert script.snippet(data, 3, 5, 20) is None and script.snippet(data, 90, 5, 20) is None
    assert script.quantile_summary(np.array([np.nan])) == {"n": 0}


def _signal(root: Path, recording: Recording, config: PreprocessingConfig) -> NDArray[np.float32]:
    """A 10 Hz wave with a channel profile and weak noise; channel 0 is 5 times larger inside the six marked seconds."""
    assert config.normalization == "none" and config.clip is None, "the analysis must read the signal without the scale"
    time = np.arange(recording.n_samples) / recording.sfreq
    noise = 0.05 * np.random.default_rng(len(recording.edf_path)).standard_normal((len(config.channels), time.size))
    data = np.stack([(1 + 0.1 * channel) * np.sin(2 * np.pi * 10 * time) for channel in range(len(config.channels))])
    data = data + noise
    for second in (3, 5, 7, 9, 11, 13):
        data[0, round(second * recording.sfreq) : round((second + 1) * recording.sfreq)] *= 5.0
    return (1e-5 * data).astype(np.float32)


def test_collect_and_render_on_a_synthetic_manifest(
    script: SimpleNamespace,
    corpus_files: tuple[Path, Path],
    mini_corpus: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, identities = corpus_files
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            input_mode="bipolar",
            highpass_hz=None,
            notch_hz=(),
            lowpass_hz=30.0,
            normalization="mad",
            normalization_scope="recording",
            clip=50.0,
        ),
        splits=SplitConfig(n_folds=3),
    )
    build_manifest(CorpusLayout(root, "synthetic"), identities, config, tmp_path / "scaled")
    monkeypatch.setattr("eeg_compare.data.recordings.read_recording", _signal)
    common = ["collect", "--root", str(root), "--manifest", str(tmp_path / "scaled")]
    output = tmp_path / "exploration"
    assert script.main([*common, "--output", str(output)]) == 0

    text = (output / "metadata.json").read_text()
    metadata = json.loads(text)
    assert metadata["recordings_read"] == 3 and metadata["recordings_available"] == 3, "the evaluation set is closed"
    assert metadata["events"] == 18 and metadata["controls"] == 0 and metadata["gallery_events"] == 18
    assert metadata["segments"] == 6 and metadata["band_hz"] == [None, 30.0] and "patient" not in text
    recordings = pl.read_parquet(output / "recordings.parquet")
    assert recordings.height == 3 * 22 and "patient_id" not in recordings.columns
    assert recordings["rows_spsw"].unique().to_list() == [1] and recordings["flat_share"].max() == 0.0
    assert set(script.QUALITY_COLUMNS) < set(recordings.columns)
    assert recordings.filter(pl.col("channel_index") == 1)["rel_alpha"].min() > 0.9
    events = pl.read_parquet(output / "events.parquet")
    assert events.height == 18 and events["kind"].unique().to_list() == ["event"]
    assert events["peak_channel"].unique().to_list() == [0.0] and events["n_marked"].unique().to_list() == [1]
    assert events["peak"].min() > 3.0, "the marked seconds of channel 0 are 5 times larger"
    assert sorted(events["label"].unique().to_list()) == sorted(script.LABELS)
    spectra = np.load(output / "spectra.npz")
    assert spectra["mean"].shape == spectra["median"].shape == (3, 22, 251) and spectra["recording_ids"].shape == (3,)
    assert spectra["freqs"][int(np.argmax(spectra["median"][0, 1]))] == pytest.approx(10.0)
    segments = np.load(output / "segments.npz")
    assert segments["rms"].shape == (6, 22) and segments["marks"].shape == (6, 6)
    assert segments["marks"][0].tolist() == [True, True, True, True, False, False]
    assert segments["marks"][1].tolist() == [False, False, False, False, True, True]
    gallery, table = np.load(output / "gallery.npz"), pl.read_parquet(output / "gallery.parquet")
    assert gallery["wide"].shape == gallery["band"].shape == (18, 22, 2000) and gallery["scale"].shape == (18, 22)
    assert table.height == 18 and table["channels"].to_list() == [[0]] * 18
    assert sorted(table["draw_rank"].to_list()) == list(range(18)) and metadata["gallery_min_gap_seconds"] == 8.0
    assert gallery["control"].shape == (18, 22, 2000) and np.isnan(gallery["control"]).all()
    assert not table["has_control"].any(), "this manifest has no displaced control"

    assert script.main([*common, "--output", str(output)]) == 2, "an existing directory is not replaced"
    assert script.main([*common, "--output", str(tmp_path / "scaled" / "inside")]) == 2
    limited = tmp_path / "limited"
    assert script.main([*common, "--output", str(limited), "--limit", "2", "--events-per-class", "1"]) == 0
    assert json.loads((limited / "metadata.json").read_text())["recordings_read"] == 2
    assert pl.read_parquet(limited / "gallery.parquet").height == 5 + 2, "one event of five classes, and all spikes"
    plain = ["collect", "--root", str(mini_corpus[0]), "--manifest", str(mini_corpus[1])]
    assert script.main([*plain, "--output", str(tmp_path / "plain")]) == 2, "a manifest without the recording scale"

    pytest.importorskip("matplotlib")
    figures = tmp_path / "figures"
    assert script.main(["render", "--input", str(output), "--output", str(figures)]) == 0
    expected = [
        "psd_traces.png",
        "psd_by_content.png",
        "psd_outliers.csv",
        "channel_measures.png",
        "channel_profile.png",
        "channel_outliers.csv",
        "segments_by_class.png",
        "event_measures.png",
        "event_alignment.png",
        "summary.json",
        *[f"events_{label}_{view}_1.png" for label in script.LABELS for view in ("wide", "model")],
    ]
    assert all((figures / name).is_file() for name in expected)
    summary = json.loads((figures / "summary.json").read_text())
    assert summary["recordings"] == 3 and summary["gallery"]["spsw"] == 3
    assert summary["events"]["spsw"]["peak:event"]["n"] == 3 and summary["events"]["spsw"]["peak:displaced"]["n"] == 0
    assert summary["alignment"]["spsw"]["events"] == 3 and summary["alignment"]["spsw"]["clusters"] == 3
    assert pl.read_csv(figures / "psd_outliers.csv").height == 3
    assert script.main(["render", "--input", str(output), "--output", str(figures)]) == 2


def test_the_keep_mask_leaves_loud_stretches_out_of_the_measures(script: SimpleNamespace) -> None:
    rng = np.random.default_rng(4)
    data = rng.standard_normal((2, int(120 * SFREQ)))
    data[1, : int(6 * SFREQ)] *= 20.0
    freqs, mean, median = measures.welch_spectra(data, SFREQ)
    everything = np.ones(data.shape[1], dtype=bool)
    same = measures.welch_spectra(data, SFREQ, keep=everything)
    assert np.allclose(same[1], mean) and np.allclose(same[2], median), "a mask that keeps all changes nothing"
    keep = everything.copy()
    keep[: int(6 * SFREQ)] = False
    kept = measures.welch_spectra(data, SFREQ, keep=keep)
    assert measures.spectral_measures(freqs, mean, median)["burst_ratio"][1] > 3.0
    assert measures.spectral_measures(*kept)["burst_ratio"][1] == pytest.approx(1.0, abs=0.15)
    with pytest.raises(ValueError, match="no kept piece"):
        measures.welch_spectra(data, SFREQ, keep=~everything)
    with pytest.raises(ValueError, match="per sample"):
        measures.welch_spectra(data, SFREQ, keep=everything[:-1])

    loud = measures.loud_segments(np.array([[1.0, 1.0, 5.0], [4.0, 4.0, 0.1]]), 3.0)
    assert loud.tolist() == [False, True], "one loud channel does not make a segment loud"
    assert measures.loud_segments(np.zeros((0, 3)), 3.0).shape == (0,)
    mask = measures.keep_mask(6250, loud, SFREQ)
    assert mask.sum() == 3750 and mask[:2500].all() and not mask[2500:5000].any() and mask[5000:].all()

    still = rng.standard_normal((2, int(20 * SFREQ)))
    still[1, : int(10 * SFREQ)] = 0.5
    late = np.arange(still.shape[1]) >= int(10 * SFREQ)
    assert measures.flat_share(still, SFREQ, keep=late).tolist() == [0.0, 0.0]
    assert np.isnan(measures.flat_share(still, SFREQ, keep=np.zeros(still.shape[1], dtype=bool))).all()
    scaled = rng.standard_normal((2, 10_000))
    scaled[1, :100] = 60.0
    found = measures.amplitude_measures(scaled, 50.0, keep=np.arange(10_000) >= 100)
    assert found["share_large"].tolist() == [0.0, 0.0] and found["max_abs"][1] < 10.0

    assert (
        script.resolve_recordings(["abc"], ["abc1", "abd2"]) == {"abc1"} and script.resolve_recordings([], []) == set()
    )
    for prefix in ("ab", "", "zz"):
        with pytest.raises(ValueError, match="must name one"):
            script.resolve_recordings([prefix], ["abc1", "abd2"])

    model = 0.1 * rng.standard_normal((4, 3000))
    example = {
        "example_id": "event",
        "source_example_id": "event",
        "kind": "event",
        "label": "artf",
        "recording_id": "r",
        "annotation_start_seconds": 3.0,
        "annotation_stop_seconds": 4.0,
        "start_sample": 250,
        "n_samples": 1250,
        "onset_offset_samples": 500.0,
    }
    control = {**example, "example_id": "control", "kind": "displaced", "start_sample": 1500}
    keep = np.ones(3000, dtype=bool)
    keep[800] = False
    rows = script.event_rows(model, [example, control], {"event": [1]}, SFREQ, 50.0, keep)
    assert [row["loud"] for row in rows] == [True, False]
    assert [row["loud"] for row in script.event_rows(model, [example], {"event": [1]}, SFREQ, 50.0)] == [False]


def _loud_signal(root: Path, recording: Recording, config: PreprocessingConfig) -> NDArray[np.float32]:
    """The signal of ``_signal``; the second recording is 10 times larger on all channels in its last 10 s."""
    data = _signal(root, recording, config)
    if recording.edf_path.endswith("record-1.edf"):
        data[:, round(10 * recording.sfreq) :] *= 10.0
    return data


def test_collect_applies_the_two_removal_rules(
    script: SimpleNamespace, corpus_files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eeg_compare.data.manifest import load_manifest

    root, identities = corpus_files
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            input_mode="bipolar",
            highpass_hz=None,
            notch_hz=(),
            lowpass_hz=30.0,
            normalization="mad",
            normalization_scope="recording",
            clip=50.0,
        ),
        splits=SplitConfig(n_folds=3),
    )
    build_manifest(CorpusLayout(root, "synthetic"), identities, config, tmp_path / "scaled")
    ids = {r.edf_path: r.recording_id for r in load_manifest(tmp_path / "scaled").recordings}
    common = ["collect", "--root", str(root), "--manifest", str(tmp_path / "scaled")]

    monkeypatch.setattr("eeg_compare.data.recordings.read_recording", _signal)
    nothing = [*common, "--output", str(tmp_path / "nothing"), "--max-segment-rms", "0.5"]
    assert script.main(nothing) == 2 and not (tmp_path / "nothing").exists(), "every segment is above the limit"
    assert script.main([*common, "--output", str(tmp_path / "bad"), "--exclude-recording", "no such id"]) == 2
    assert script.main([*common, "--output", str(tmp_path / "bad"), "--max-segment-rms", "0"]) == 2

    monkeypatch.setattr("eeg_compare.data.recordings.read_recording", _loud_signal)
    output = tmp_path / "ruled"
    rules = ["--exclude-recording", ids["train/record-0.edf"][:16], "--max-segment-rms", "3"]
    assert script.main([*common, "--output", str(output), *rules]) == 0
    metadata = json.loads((output / "metadata.json").read_text())
    found = metadata["rules"]
    assert metadata["recordings_read"] == 2 and metadata["recordings_available"] == 3 and metadata["clusters"] == 2
    assert found["excluded_recordings"] == [ids["train/record-0.edf"]] and found["max_segment_rms"] == 3.0
    assert found["loud_segments"] == 1 and found["recordings_with_a_loud_segment"] == 1
    assert found["loud_share"] == pytest.approx(0.25) and found["recordings_without_kept_signal"] == []
    assert found["examples_in_loud_segments"] == {"event:artf": 1, "event:bckg": 1}
    assert metadata["events"] == 10 and metadata["gallery_events"] == 10
    recordings = pl.read_parquet(output / "recordings.parquet")
    assert ids["train/record-0.edf"] not in recordings["recording_id"].to_list() and recordings.height == 2 * 22
    kept = recordings.group_by("recording_id").agg(pl.col("kept_seconds").first(), pl.col("seconds").first())
    by_id = {row["recording_id"]: row for row in kept.iter_rows(named=True)}
    assert (
        by_id[ids["train/record-1.edf"]]["kept_seconds"] == 10.0 and by_id[ids["train/record-1.edf"]]["seconds"] == 20.0
    )
    assert by_id[ids["train/record-2.edf"]]["kept_seconds"] == 20.0
    events = pl.read_parquet(output / "events.parquet")
    loud_recording = events.filter(pl.col("recording_id") == ids["train/record-1.edf"])
    assert sorted(loud_recording["label"].to_list()) == ["eyem", "gped", "pled", "spsw"]
    segments = np.load(output / "segments.npz")
    assert segments["loud"].sum() == 1 and segments["rms"].shape == (4, 22)
    assert np.load(output / "spectra.npz")["median"].shape == (2, 22, 251)

    pytest.importorskip("matplotlib")
    figures = tmp_path / "ruled-figures"
    assert script.main(["render", "--input", str(output), "--output", str(figures)]) == 0
    summary = json.loads((figures / "summary.json").read_text())
    assert summary["rules"]["loud_segments"] == 1 and (figures / "segments_by_class.png").is_file()
    assert summary["segments"]["spsw"]["n"] == 2 and summary["segments"]["artf"]["n"] == 1, "three kept segments"


def test_the_choice_of_windows_follows_the_time_only() -> None:
    loud = np.array([False, False, True, True, True, False, False, False, True, False])
    assert measures.choose_windows(loud, 4) == [0, 2, 8, 9], "the first and the last segment of each group"
    assert measures.choose_windows(np.array([False, True, False, False, False]), 4) == [0, 1, 3, 4]
    assert measures.choose_windows(np.zeros(3, dtype=bool), 2) == [0, 2], (
        "with no loud segment the others fill the count"
    )
    assert measures.choose_windows(np.array([True, False]), 8) == [0, 1]
    assert measures.choose_windows(np.zeros(0, dtype=bool), 4) == []
    with pytest.raises(ValueError, match="positive"):
        measures.choose_windows(loud, 0)


def test_traces_show_what_the_rule_leaves_out(
    script: SimpleNamespace, corpus_files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eeg_compare.data.manifest import load_manifest

    root, identities = corpus_files
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            input_mode="bipolar",
            highpass_hz=None,
            notch_hz=(),
            lowpass_hz=30.0,
            normalization="mad",
            normalization_scope="recording",
            clip=50.0,
        ),
        splits=SplitConfig(n_folds=3),
    )
    build_manifest(CorpusLayout(root, "synthetic"), identities, config, tmp_path / "scaled")
    ids = {r.edf_path: r.recording_id for r in load_manifest(tmp_path / "scaled").recordings}
    monkeypatch.setattr("eeg_compare.data.recordings.read_recording", _loud_signal)
    common = ["traces", "--root", str(root), "--manifest", str(tmp_path / "scaled")]
    one = ["--recording", ids["train/record-1.edf"][:16], "--window-seconds", "10"]
    output = tmp_path / "traces"
    assert script.main([*common, "--output", str(output), *one, "--count", "2"]) == 0
    text = (output / "metadata.json").read_text()
    metadata = json.loads(text)
    assert "patient" not in text and metadata["max_segment_rms"] == 3.0 and metadata["times_given"] == []
    assert metadata["recordings"][0]["loud_segments"] == 1 and metadata["recordings"][0]["windows"] == 2
    table = pl.read_parquet(output / "traces.parquet")
    assert table["start_seconds"].to_list() == [0.0, 10.0] and table["left_out_share"].to_list() == [0.0, 1.0]
    stored, overview = np.load(output / "traces.npz"), np.load(output / "overview.npz")
    assert stored["wide"].shape == stored["band"].shape == (2, 22, 2500) and stored["scale"].shape == (2, 22)
    assert np.abs(stored["band"][1]).max() > 5 * np.abs(stored["band"][0, 1:]).max(), "the loud half is 10 times larger"
    assert overview["loud_0"].tolist() == [False, True] and overview["marks_0"].shape == (2, 6)

    timed = tmp_path / "timed"
    assert script.main([*common, "--output", str(timed), *one, "--at", "5", "--at", "100"]) == 0
    table = pl.read_parquet(timed / "traces.parquet")
    assert table["start_seconds"].to_list() == [5.0, 10.0], "a window that leaves the recording is moved inside it"
    assert table["left_out_share"].to_list() == [0.5, 1.0]

    assert script.main([*common, "--output", str(output), *one]) == 2, "an existing directory is not replaced"
    assert script.main([*common, "--output", str(tmp_path / "none")]) == 2, "no recording was named"
    assert script.main([*common, "--output", str(tmp_path / "none"), "--recording", "no such id"]) == 2
    long_window = ["--recording", ids["train/record-1.edf"][:16], "--window-seconds", "30"]
    assert script.main([*common, "--output", str(tmp_path / "none"), *long_window]) == 2
    assert not (tmp_path / "none").exists()

    pytest.importorskip("matplotlib")
    figures = tmp_path / "trace-figures"
    assert script.main(["render-traces", "--input", str(output), "--output", str(figures)]) == 0
    prefix = ids["train/record-1.edf"][:8]
    assert (figures / f"traces_{prefix}_wide.png").is_file() and (figures / f"traces_{prefix}_model.png").is_file()
    assert script.main(["render-traces", "--input", str(output), "--output", str(figures)]) == 2


def test_a_loud_segment_can_need_a_level_of_its_own() -> None:
    rms = np.array([[1.0, 1.0, 5.0], [4.0, 4.0, 0.1], [4.0, 4.0, 4.0]])
    assert measures.segment_level(rms, np.array([2.0, 2.0, 2.0])).tolist() == [2.0, 8.0, 8.0]
    assert measures.segment_level(np.zeros((0, 3)), np.ones(3)).shape == (0,)
    level = np.array([10.0, 40.0, 15.0])
    assert measures.loud_segments(rms, 3.0).tolist() == [False, True, True]
    assert measures.loud_segments(rms, 3.0, level, 20.0).tolist() == [False, True, False]
    assert measures.loud_segments(rms, 3.0, level, 50.0).tolist() == [False, False, False]
    assert measures.loud_segments(rms, 3.0, 100.0 * level, 20.0).tolist() == [False, True, True], (
        "never more than before"
    )
    for arguments in ((level, None), (None, 20.0)):
        with pytest.raises(ValueError, match="come together"):
            measures.loud_segments(rms, 3.0, *arguments)
    with pytest.raises(ValueError, match="one level per segment"):
        measures.loud_segments(rms, 3.0, level[:2], 20.0)
    with pytest.raises(ValueError, match="one scale per channel"):
        measures.segment_level(rms, np.ones(2))


def test_collect_and_traces_use_the_level_condition(
    script: SimpleNamespace, corpus_files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eeg_compare.data.manifest import load_manifest

    root, identities = corpus_files
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            input_mode="bipolar",
            highpass_hz=None,
            notch_hz=(),
            lowpass_hz=30.0,
            normalization="mad",
            normalization_scope="recording",
            clip=50.0,
        ),
        splits=SplitConfig(n_folds=3),
    )
    build_manifest(CorpusLayout(root, "synthetic"), identities, config, tmp_path / "scaled")
    ids = {r.edf_path: r.recording_id for r in load_manifest(tmp_path / "scaled").recordings}
    monkeypatch.setattr("eeg_compare.data.recordings.read_recording", _loud_signal)
    common = ["collect", "--root", str(root), "--manifest", str(tmp_path / "scaled")]

    low = tmp_path / "low"
    assert script.main([*common, "--output", str(low), "--max-segment-rms", "3", "--min-loud-level-uv", "100"]) == 0
    found = json.loads((low / "metadata.json").read_text())["rules"]
    assert found["loud_segments"] == 1 and found["min_loud_level_uv"] == 100.0
    segments = np.load(low / "segments.npz")
    assert segments["level_uv"].shape == (6,) and 100.0 < segments["level_uv"][segments["loud"]][0] < 200.0
    assert segments["level_uv"][~segments["loud"]].max() < 30.0, "the ordinary segments are far below the limit"

    high = tmp_path / "high"
    assert script.main([*common, "--output", str(high), "--max-segment-rms", "3", "--min-loud-level-uv", "200"]) == 0
    metadata = json.loads((high / "metadata.json").read_text())
    assert metadata["rules"]["loud_segments"] == 0 and metadata["rules"]["examples_in_loud_segments"] == {}
    assert metadata["events"] == 18, "a segment below the level is not left out"

    alone = [*common, "--output", str(tmp_path / "alone"), "--min-loud-level-uv", "20"]
    assert script.main(alone) == 2 and not (tmp_path / "alone").exists(), "the level needs the limit of the RMS"
    negative = [*common, "--output", str(tmp_path / "alone"), "--max-segment-rms", "3", "--min-loud-level-uv", "0"]
    assert script.main(negative) == 2

    shown = ["traces", "--root", str(root), "--manifest", str(tmp_path / "scaled"), "--window-seconds", "10"]
    shown += ["--recording", ids["train/record-1.edf"][:16], "--count", "2", "--min-loud-level-uv", "200"]
    assert script.main([*shown, "--output", str(tmp_path / "traces")]) == 0
    table = pl.read_parquet(tmp_path / "traces" / "traces.parquet")
    assert table["left_out_share"].to_list() == [0.0, 0.0]
    assert json.loads((tmp_path / "traces" / "metadata.json").read_text())["min_loud_level_uv"] == 200.0
