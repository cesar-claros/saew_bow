"""The last step of the slice: the three methods on both targets; run on the HPC."""

from __future__ import annotations

import json
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from eeg_compare.data.annotations import MONTAGE
from eeg_compare.data.config import ExampleConfig, PipelineConfig, PreprocessingConfig, SplitConfig
from eeg_compare.data.dataset import TUEVReader
from eeg_compare.data.manifest import CorpusLayout, Manifest, build_manifest, load_manifest
from eeg_compare.data.recordings import Recording
from eeg_compare.slice.exposure import ExposureConfig, build_plans, write_plans
from eeg_compare.slice.final import (
    FINAL_ARMS,
    evaluate_final,
    measure_final,
    render_final,
    residual_shares,
    run_final,
)
from eeg_compare.slice.report import load_run, read_run, render
from eeg_compare.slice.runner import Settings
from eeg_compare.slice.study import Study, load_study

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_slice.py"
SMALL = Settings(
    n_atoms=4,
    seeds=(0,),
    forest_seeds=(0,),
    forest_trees=5,
    kmeans_passes=10,
    null_permutations=2,
    max_passes=3,
    gradient_steps=30,
    gradient_segments=2,
    n_jobs=1,
    device="cpu",
)


def _signal(root: Path, recording: Recording, config: PreprocessingConfig) -> NDArray[np.float32]:
    """Noise with a 10 Hz burst in each labeled second, on the channels that name the class of the second."""
    index = int(Path(recording.edf_path).stem.split("-")[1])
    data = np.random.default_rng(index).standard_normal((len(config.channels), recording.n_samples))
    time = np.arange(250) / 250.0
    for label in range(6):
        first = (3 + 2 * label) * 250
        data[label::6, first : first + 250] += 4.0 * np.sin(2 * np.pi * 10.0 * time)
    return data.astype(np.float32)


@pytest.fixture
def corpus(
    tmp_path: Path, larger_corpus_files: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Six training patients in a manifest that the slice can read, with two folds."""
    root, identities = larger_corpus_files
    config = PipelineConfig(
        preprocessing=PreprocessingConfig(
            input_mode="bipolar",
            highpass_hz=None,
            notch_hz=(),
            normalization="mad",
            normalization_scope="recording",
            clip=50.0,
        ),
        examples=ExampleConfig(displaced_controls=True, displaced_gap_seconds=0.0),
        splits=SplitConfig(n_folds=2),
    )
    directory = tmp_path / "slice-manifest"
    build_manifest(CorpusLayout(root, "synthetic"), identities, config, directory)
    monkeypatch.setattr("eeg_compare.data.dataset.read_recording", _signal)
    return root, directory


@pytest.fixture
def manifest(corpus: tuple[Path, Path]) -> Manifest:
    return load_manifest(corpus[1])


@pytest.fixture
def study(corpus: tuple[Path, Path], manifest: Manifest) -> Study:
    return load_study(manifest, build_plans(manifest, ExposureConfig()), TUEVReader(corpus[0], manifest))


def _scales(manifest: Manifest) -> dict[str, NDArray[np.float64]]:
    rng = np.random.default_rng(7)
    return {
        row.recording_id: np.exp(rng.normal(-11.0, 0.3, len(MONTAGE)))
        for row in manifest.recordings
        if row.official_split == "train"
    }


def _six(first: str, second: str, logistic: float, forest: float) -> list[dict[str, Any]]:
    values = (("logistic", logistic), ("forest", forest))
    return [{"first": first, "second": second, "head": head, "difference": value} for head, value in values]


def _pairs(
    first: str,
    second: str,
    label: str,
    logistic: tuple[float, float],
    forest: tuple[float, float],
    readout: str = "full",
) -> list[dict[str, Any]]:
    return [
        {
            "first": f"{first}/{head}/{readout}",
            "second": f"{second}/{head}/{readout}",
            "class": label,
            "difference": value,
            "low": low,
        }
        for head, (value, low) in (("logistic", logistic), ("forest", forest))
    ]


def _numbers(six: list[dict[str, Any]], pairs: list[dict[str, Any]], budget: list[float]) -> dict[str, Any]:
    return {"margin": 0.033, "six_class": six, "recording": {"differences": pairs}, "budget": budget}


def test_the_share_of_the_residual_decrease_tells_whether_a_fit_still_moved() -> None:
    flat_end = residual_shares([0.90, 0.80, 0.75, 0.72, 0.705, 0.70, 0.70, 0.70])
    assert flat_end["share"] == pytest.approx(1.0) and flat_end["residual_first"] == 0.90
    assert (flat_end["residual_three_quarters"], flat_end["residual_last"]) == (0.70, 0.70)
    # a residual that still falls at the same rate has three quarters of its decrease at three quarters of the passes
    falling = residual_shares([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
    assert falling["share"] == pytest.approx(0.5 / 0.7) and falling["residual_three_quarters"] == 0.5
    fifteen = residual_shares([1.0 - 0.01 * number for number in range(15)])
    assert fifteen["residual_three_quarters"] == pytest.approx(1.0 - 0.11) and fifteen["share"] == pytest.approx(
        11 / 14
    )
    # too few passes, or a residual that does not decrease, give no share
    assert residual_shares([0.9, 0.8, 0.7])["share"] is None and residual_shares([0.9])["share"] is None
    assert (
        residual_shares([0.7, 0.7, 0.7, 0.7])["share"] is None
        and residual_shares([0.7, 0.6, 0.8, 0.9])["share"] is None
    )


def test_the_rules_of_the_last_step() -> None:
    six = [
        *_six("S1-L2", "spectral", -0.02, -0.05),
        *_six("SF-L1", "spectral", 0.04, 0.05),
        *_six("SR-L5", "spectral", 0.04, 0.02),
        *_six("S1-L2", "S1-frozen-data", 0.024, 0.019),
        *_six("SF-L1", "SF-start", 0.05, 0.04),
        *_six("SR-L5", "SR-start", 0.10, 0.08),
    ]
    pairs = [
        *_pairs("SR-L5", "spectral", "gped", (0.05, 0.01), (0.06, 0.02)),
        # an interval that holds zero on one head does not count
        *_pairs("SR-L5", "spectral", "spsw", (0.05, -0.01), (0.06, 0.02)),
        *_pairs("S1-L2", "spectral", "spsw", (-0.30, -0.42), (-0.19, -0.33)),
        # the rule reads the full readout, not the labeled second alone
        *_pairs("S1-L2", "spectral", "gped", (0.20, 0.10), (0.20, 0.10), readout="event"),
        *_pairs("SR-L5", "SR-start", "spsw", (0.10, 0.02), (0.10, 0.03)),
    ]
    found = evaluate_final(_numbers(six, pairs, [0.97, 0.99]))
    methods = found["methods"]
    assert methods["[1]"]["outcome"] == "no_advantage" and not any(methods["[1]"]["beats_band_power"].values())
    assert methods["[2]"]["beats_band_power"] == {"six_class": True, "spsw": False, "gped": False}
    assert methods["[2]"]["outcome"] == "beats_band_power"
    assert methods["[4]"]["beats_band_power"] == {"six_class": False, "spsw": False, "gped": True}
    assert methods["[4]"]["learning_adds"] == {"six_class": True, "spsw": True, "gped": False}
    assert found["overall"] == "advantage" and found["budget_enough"]
    # without a gain over band power, a gain over the start is the outcome
    weaker = [row for row in six if (row["first"], row["second"]) != ("SF-L1", "spectral")]
    found = evaluate_final(_numbers(weaker, pairs[2:], [0.97, 0.99]))
    assert [found["methods"][name]["outcome"] for name in ("[1]", "[2]", "[4]")] == [
        "no_advantage",
        "learning_adds",
        "learning_adds",
    ]
    assert found["overall"] == "no_advantage"
    budgets: list[list[Any]] = [[0.97, 0.90], [], [0.97, float("nan")], [0.97, None], [None]]
    for budget in budgets:
        assert not evaluate_final(_numbers(six, pairs, budget))["budget_enough"]


def test_the_last_step_runs_both_targets_and_a_second_call_continues(
    study: Study, manifest: Manifest, tmp_path: Path
) -> None:
    scales = _scales(manifest)
    output = tmp_path / "final"
    messages: list[str] = []
    report = run_final(study, manifest, scales, SMALL, output, {"name": "test"}, messages.append)
    assert [message.split(":")[0] for message in messages] == ["fold-0", "fold-1", "repeat-0"]
    assert report["step"] == "final" and report["gate_6"]["equal_predictions"]
    assert report["gate_determinism"]["equal_scores"] and report["gate_determinism"]["by_head"] == {
        "logistic": 0.0,
        "forest": 0.0,
    }
    assert sorted(path.name for path in output.iterdir()) == [
        "config.json",
        "examples.parquet",
        "folds",
        "pairs.parquet",
        "predictions.parquet",
        "report.json",
    ]
    assert len(list((output / "folds").iterdir())) == 9
    assert all({row["arm"] for row in rows} == {"S1-L2", "SF-L1"} and len(rows) == 2 for rows in report["fits"])
    gradient = report["gradient_fits"][0]
    assert len(gradient) == 1 and gradient[0]["arm"] == "SR-L5" and gradient[0]["steps"] >= 30
    assert gradient[0]["epochs"] == len(gradient[0]["residuals"]) >= 4 and 0.0 < gradient[0]["residual_first"] <= 1.5
    assert "share" in gradient[0] and gradient[0]["effective_atoms"] > 0
    assert set(report["gate_determinism"]["by_arm"].values()) == {0.0}
    predictions, pairs = pl.read_parquet(output / "predictions.parquet"), pl.read_parquet(output / "pairs.parquet")
    assert set(predictions["arm"].unique().to_list()) == {*FINAL_ARMS, "prior", "spectral-null"}
    assert set(pairs["arm"].unique().to_list()) == {*FINAL_ARMS, "spectral-null"}
    groups = pairs.group_by("arm", "seed", "head", "readout").agg(pl.col("example_id").n_unique().alias("events"))
    assert set(groups["events"].to_list()) == {36}

    data = load_run(output)
    summary = read_run(output, 50, 0, data)
    gates = summary["gates"]
    assert summary["step"] == "final" and len(summary["fits"]) == 4
    assert gates["gate_2"]["passes"] and gates["gate_5"]["passes"] and gates["gate_6"]["passes"]
    assert len(gates["gate_5"]["rows"]) == 6 * 4 and "balanced_accuracy" in gates["gate_3"]
    numbers = measure_final(output, data, 0.033, 50, 0)
    assert set(numbers["scores"]) == set(FINAL_ARMS) and len(numbers["six_class"]) == 9 * 2
    assert len(numbers["recording"]["differences"]) == 9 * 2 * 2 * 6 and len(numbers["budget"]) == 2
    assert {row["first"] for row in numbers["six_class"]} == {"S1-L2", "SF-L1", "SR-L5"}
    outcomes = evaluate_final(numbers)
    assert set(outcomes["methods"]) == {"[1]", "[2]", "[4]"} and outcomes["overall"] in ("advantage", "no_advantage")
    assert all(
        method["outcome"] in ("beats_band_power", "learning_adds", "no_advantage")
        for method in outcomes["methods"].values()
    )
    text = render(summary) + render_final(numbers, outcomes)
    for part in (
        "Slice, step final",
        "Last step: the three methods",
        "Recording test, readout full",
        "Gradient fits",
        "Overall:",
    ):
        assert part in text

    with pytest.raises(ValueError, match="complete run"):
        run_final(study, manifest, scales, SMALL, output, {"name": "test"})
    partial = tmp_path / "partial"
    (partial / "folds").mkdir(parents=True)
    for name in ("config.json", "folds/fold-0.json", "folds/fold-0.parquet", "folds/fold-0-pairs.parquet"):
        shutil.copy(output / name, partial / name)
    messages.clear()
    run_final(study, manifest, scales, SMALL, partial, {"name": "test"}, messages.append)
    assert [message.split(":")[0] for message in messages] == ["fold-1", "repeat-0"]
    assert pl.read_parquet(partial / "predictions.parquet").equals(predictions)
    assert pl.read_parquet(partial / "pairs.parquet").equals(pairs)
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(output / "config.json", other / "config.json")
    with pytest.raises(ValueError, match="other settings"):
        run_final(study, manifest, scales, SMALL, other, {"name": "another"})


def test_the_script_runs_the_last_step(
    corpus: tuple[Path, Path], manifest: Manifest, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
    root, directory = corpus
    plans = tmp_path / "plans"
    write_plans(manifest, ExposureConfig(), plans)
    scales = tmp_path / "scales.json"
    content = {
        "band_hz": [None, None],
        "measure_1_profile": {"profile_factor_by_channel": {name: 1.0 for name in MONTAGE}},
        "scales": [{"recording_id": name, "scale": value.tolist()} for name, value in _scales(manifest).items()],
    }
    scales.write_text(json.dumps(content), encoding="utf-8")
    output = tmp_path / "final"
    arguments = ["--root", str(root), "--manifest", str(directory), "--plans", str(plans), "--scales", str(scales)]
    options = ["--smoke", "--device", "cpu", "--jobs", "1", "--draws", "20"]
    assert script.main(["final", *arguments, "--output", str(output), *options]) == 0
    printed = capsys.readouterr().out
    for part in (
        "Read 6 recordings: 36 events",
        "fold-0:",
        "repeat-0:",
        "6 determinism  PASS",
        "Last step: the three methods",
    ):
        assert part in printed
    summary = tmp_path / "summary.json"
    assert script.main(["read", "--run", str(output), "--draws", "20", "--output", str(summary)]) == 0
    assert "Overall:" in capsys.readouterr().out
    assert set(json.loads(summary.read_text())["outcomes"]) == {"methods", "overall", "budget_enough"}
    assert script.main(["final", *arguments, "--output", str(output), *options]) == 2
    assert "complete run" in capsys.readouterr().err
