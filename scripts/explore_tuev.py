"""Exploratory analysis of the TUEV training recordings and events; ``collect`` executes on the HPC.

The script describes the data before any change of a model. It fits nothing and
decides nothing. It reads the training recordings of a completed manifest only;
the evaluation set stays closed.

``collect`` reads every training recording three times through the audited reader
of the pipeline and writes tables and arrays to a new directory:

- raw (no filter, no scale): the mean and the median Welch spectrum of every
  channel, and the measures of signal quality (``recordings.parquet``,
  ``spectra.npz``);
- the band of the manifest, in the robust units of the study and with its clip:
  the energy of every channel in segments of 10 s (``segments.npz``), and the
  measures of every kept event and of its displaced control (``events.parquet``);
- 1 to 70 Hz with the 60 Hz notch, only for the recordings of the gallery: the
  samples around a fixed draw of events, beside the same samples in the band of
  the manifest (``gallery.npz``, ``gallery.parquet``).

``render`` draws the figures and the lists of unusual recordings and channels
from such a directory. It needs matplotlib and no signal, so it also runs on a
copied directory.

Two removal rules can be set for ``collect``, and both are off by default:
``--exclude-recording`` leaves a recording out, and ``--max-segment-rms`` leaves
out the segments of 10 s whose median channel RMS in the study input is above
the limit. With ``--min-loud-level-uv``, such a segment must also have a level
above that value in microvolts, so that an ordinary signal in an almost flat
recording is not left out. All of them use the signal only, and no annotation.

``traces`` stores windows of chosen recordings, also where no mark is, and
``render-traces`` draws them. They show what the rule of the loud segments
leaves out in one recording.

What the lists mean. A recording or a channel in a list is unusual in one
measure. The list is a pointer to a trace that a person must look at. It is not a
removal rule. In EEG the events are themselves outliers: ``segments_by_class.png``
shows how many marked segments a rule on energy would remove.

The tables hold the number of a cluster and the hash of a recording, and no
patient identifier. Run from the repository root with ``PYTHONPATH=src``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

LABELS = ("spsw", "gped", "pled", "eyem", "artf", "bckg")
EPILEPTIFORM = ("spsw", "gped", "pled")
WIDE_HZ = (1.0, 70.0)
WIDE_NOTCH_HZ = (60.0,)
GALLERY_BEFORE_SECONDS = 3.0
GALLERY_AFTER_SECONDS = 5.0
TRACE_SECONDS = 20.0
TRACE_WINDOWS = 8
MODEL_ROW_UNITS = 6.0  # row spacing of a gallery in the study input, the same on every page
EVENTS_PER_CLASS = 48
SPIKE_EVENTS = 150
EVENT_COLUMNS = (
    "peak",
    "peak_sign",
    "peak_channel",
    "peak_seconds",
    "half_width_seconds",
    "range",
    "line_length",
    "extent",
    "rank1_share",
    "energy_marked",
    "energy_second",
)
QUALITY_COLUMNS = (
    "raw_scale",
    "flat_share",
    "line_share",
    "drift_share",
    "high_share",
    "burst_ratio",
    "slope",
    "share_large",
    "share_at_clip",
    "kurtosis",
)
# Measures that are compared on a log scale, with the floor that a value of zero gets. A share of 1e-7 is
# less than one sample of a recording, so a channel with no large sample is not an outlier on the low side.
LOG_FLOORS = {
    "raw_scale": 1e-12,
    "burst_ratio": 1e-3,
    "share_large": 1e-7,
    "share_at_clip": 1e-7,
    "kurtosis": 1e-3,
    "line_share": 1e-7,
}
TWO_SIDED = frozenset({"raw_scale", "slope"})  # the other measures are unusual on the high side only
OUTLIER_Z = 5.0
EVENT_SCHEMA_TEXT = ("example_id", "source_example_id", "kind", "label", "recording_id")
EVENT_SCHEMA_WHOLE = ("n_marked", "context_samples", "cluster", "fold")
COLORS = {
    "spsw": "#c0392b",
    "gped": "#8e44ad",
    "pled": "#2471a3",
    "eyem": "#1e8449",
    "artf": "#b9770e",
    "bckg": "#566573",
}


# ---------------------------------------------------------------------------------------------------- collect


def _json_safe(value: Any) -> Any:
    """NaN and infinity as ``None``, so that a record is strict JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def snippet(data: NDArray[np.float64], onset: int, before: int, after: int) -> NDArray[np.float32] | None:
    """The samples ``onset - before`` to ``onset + after`` of ``(C, S)`` data, or ``None`` when they leave the data."""
    if onset - before < 0 or onset + after > data.shape[1]:
        return None
    return np.asarray(data[:, onset - before : onset + after], dtype=np.float32)


def event_rows(
    model: NDArray[np.float64],
    examples: list[dict[str, Any]],
    channels_of: dict[str, list[int]],
    sfreq: float,
    clip: float,
    keep: NDArray[np.bool_] | None = None,
) -> list[dict[str, Any]]:
    """The measures of the kept events and displaced controls of one recording.

    With ``keep`` (one value per sample of the recording), a row has ``loud`` set
    when a sample of its interval is not kept; without it ``loud`` is ``False``.

    Parameters
    ----------
    model : numpy.ndarray
        The study input ``(C, S)`` of the recording: robust units, clipped.
    examples : list[dict[str, Any]]
        Rows of the example table of the recording. A displaced control is read on
        the marked channels of its source event, at the same place of its context.
    channels_of : dict[str, list[int]]
        The marked channels (positions in ``model``) of every event, by example ID.
    sfreq : float
        Sampling rate of ``model``.
    clip : float
        The clip of the study input.

    Returns
    -------
    list[dict[str, Any]]
        One row per example with the measures of ``eeg_compare.eda.measures.event_measures``,
        the energy of its whole context and the share of clipped samples in its interval.
        An example whose interval leaves the recording, or whose event has no marked
        channel in the data, gives no row.
    """
    from eeg_compare.eda.measures import event_measures

    rows = []
    for example in examples:
        source = example["example_id"] if example["kind"] == "event" else example["source_example_id"]
        marked = channels_of.get(source, [])
        onset = int(example["start_sample"]) + int(round(float(example["onset_offset_samples"])))
        duration = float(example["annotation_stop_seconds"]) - float(example["annotation_start_seconds"])
        length = max(int(round(duration * sfreq)), 2)
        if not marked or onset < 0 or onset + length > model.shape[1]:
            continue
        window = model[:, onset : onset + length]
        first = max(int(example["start_sample"]), 0)
        last = min(int(example["start_sample"]) + int(example["n_samples"]), model.shape[1])
        row: dict[str, Any] = {
            "example_id": example["example_id"],
            "source_example_id": source,
            "kind": example["kind"],
            "label": example["label"],
            "recording_id": example["recording_id"],
            "onset_seconds": onset / sfreq,
            "n_marked": len(marked),
        }
        row.update(event_measures(window, marked, sfreq))
        row["energy_context"] = float((model[:, first:last] ** 2).sum())
        row["context_samples"] = last - first
        row["clip_share"] = float((np.abs(window[marked]) >= clip).mean())
        row["loud"] = bool(keep is not None and not keep[onset : onset + length].all())
        rows.append(row)
    return rows


def resolve_recordings(prefixes: list[str], known: list[str]) -> set[str]:
    """The recording IDs that the prefixes name; every prefix must name exactly one known recording.

    Raises
    ------
    ValueError
        If a prefix is empty, or names no recording or more than one.
    """
    found = set()
    for prefix in prefixes:
        matches = [name for name in known if name.startswith(prefix)] if prefix else []
        if len(matches) != 1:
            raise ValueError(f"the prefix {prefix!r} names {len(matches)} training recordings; it must name one")
        found.add(matches[0])
    return found


def collect(
    root: Path,
    manifest_dir: Path,
    output: Path,
    limit: int,
    events_per_class: int,
    spike_events: int,
    seed: int,
    exclude: list[str] | None = None,
    max_segment_rms: float | None = None,
    min_loud_level_uv: float | None = None,
) -> dict[str, Any]:
    """Read the training recordings and write the tables and arrays of the analysis to ``output``.

    Two removal rules, both off by default. ``exclude`` names recordings (by a
    prefix of their ID) that the analysis leaves out. ``max_segment_rms`` leaves out
    the loud segments of 10 s: those whose median over the channels of the RMS of
    the study input is above the limit. With ``min_loud_level_uv``, such a segment is
    left out only if its level (the median over the channels of the RMS in
    microvolts) is also above that value. The scale of a recording stays that of the
    manifest, from all its samples. The spectra, the quality measures of a channel,
    the events, the controls and the gallery then use the kept signal only. The
    segment table keeps every segment with a ``loud`` flag.

    Returns the metadata record that is also written as ``metadata.json``.

    Raises
    ------
    ValueError
        If the manifest does not scale every channel by recording with a clip, the
        output exists or lies inside the manifest directory, a prefix of ``exclude``
        does not name one training recording, or the limit is not positive.
    """
    from dataclasses import replace

    import polars as pl

    from eeg_compare.data.annotations import CLASSES, MONTAGE
    from eeg_compare.data.dataset import TUEVReader
    from eeg_compare.data.manifest import _read_annotations, load_manifest
    from eeg_compare.data.recordings import read_recording, resampled_length
    from eeg_compare.eda import measures

    if output.exists() or output.resolve().is_relative_to(manifest_dir.resolve()):
        raise ValueError("the output must be a new directory outside the manifest directory")
    manifest = load_manifest(manifest_dir)
    TUEVReader(root, manifest)  # refuses a manifest of another configuration or runtime
    config = manifest.config.preprocessing
    if (config.normalization, config.normalization_scope) != ("mad", "recording") or config.clip is None:
        raise ValueError("the analysis needs a manifest with the robust scale per recording and a clip")
    clip, sfreq = float(config.clip), float(config.target_sfreq)
    band_config = replace(config, normalization="none", clip=None)
    raw_config = replace(band_config, highpass_hz=None, lowpass_hz=None, notch_hz=())
    wide_config = replace(band_config, highpass_hz=WIDE_HZ[0], lowpass_hz=WIDE_HZ[1], notch_hz=WIDE_NOTCH_HZ)
    position = {MONTAGE.index(name): index for index, name in enumerate(config.channels)}
    labels = tuple(CLASSES.values())

    training = sorted(
        (r for r in manifest.recordings if r.official_split == "train" and not r.missing_channels),
        key=lambda recording: recording.recording_id,
    )
    if max_segment_rms is not None and not max_segment_rms > 0:
        raise ValueError("the limit of the segment RMS must be positive")
    if min_loud_level_uv is not None and (max_segment_rms is None or not min_loud_level_uv > 0):
        raise ValueError("the level of a loud segment must be positive and needs the limit of the segment RMS")
    excluded = resolve_recordings(list(exclude or []), [r.recording_id for r in training])
    allowed = [r for r in training if r.recording_id not in excluded]
    chosen = allowed[:limit] if limit > 0 else allowed
    clusters = {name: index for index, name in enumerate(sorted({r.cluster_id for r in training}))}
    folds = {entry.cluster_id: entry.validation_fold for entry in manifest.assignments}
    lengths = {r.recording_id: resampled_length(r.n_samples, r.sfreq, config.target_sfreq) for r in chosen}

    examples = (
        manifest.scan_examples()
        .filter((pl.col("official_split") == "train") & (pl.col("status") == "kept"))
        .filter(pl.col("recording_id").is_in(list(lengths)))
        .select(
            "example_id",
            "source_example_id",
            "kind",
            "label",
            "recording_id",
            "cluster_id",
            "annotation_channels",
            "annotation_start_seconds",
            "annotation_stop_seconds",
            "start_sample",
            "n_samples",
            "onset_offset_samples",
        )
        .collect()
        .sort("recording_id", "kind", "start_sample", "example_id")
    )
    by_recording: dict[str, list[dict[str, Any]]] = {}
    channels_of: dict[str, list[int]] = {}
    for example in examples.iter_rows(named=True):
        by_recording.setdefault(example["recording_id"], []).append(example)
        if example["kind"] == "event":
            channels_of[example["example_id"]] = sorted(
                {position[channel] for channel in example["annotation_channels"] if channel in position}
            )

    before, after = int(round(GALLERY_BEFORE_SECONDS * sfreq)), int(round(GALLERY_AFTER_SECONDS * sfreq))
    candidates = []
    place: dict[str, tuple[str, float]] = {}
    for example in examples.filter(pl.col("kind") == "event").iter_rows(named=True):
        onset = int(example["start_sample"]) + int(round(float(example["onset_offset_samples"])))
        if onset - before >= 0 and onset + after <= lengths[example["recording_id"]]:
            candidates.append((example["example_id"], example["label"], str(clusters[example["cluster_id"]])))
            place[example["example_id"]] = (example["recording_id"], onset / sfreq)
    quota = {label: (spike_events if label == "spsw" else events_per_class) for label in labels}
    min_gap = GALLERY_BEFORE_SECONDS + GALLERY_AFTER_SECONDS
    drawn = measures.sample_events(candidates, quota, seed, place, min_gap)
    draw_rank = {event_id: rank for rank, event_id in enumerate(drawn)}

    recording_rows: list[dict[str, Any]] = []
    event_table: list[dict[str, Any]] = []
    gallery_rows: list[dict[str, Any]] = []
    gallery_wide: list[NDArray[np.float32]] = []
    gallery_band: list[NDArray[np.float32]] = []
    gallery_control: list[NDArray[np.float32]] = []
    gallery_center: list[NDArray[np.float64]] = []
    gallery_scale: list[NDArray[np.float64]] = []
    spectra_mean: list[NDArray[np.float32]] = []
    spectra_median: list[NDArray[np.float32]] = []
    segment_rms: list[NDArray[np.float32]] = []
    segment_peak: list[NDArray[np.float32]] = []
    segment_marks: list[NDArray[np.bool_]] = []
    segment_recording: list[NDArray[np.int32]] = []
    segment_start: list[NDArray[np.float32]] = []
    segment_loud: list[NDArray[np.bool_]] = []
    segment_level: list[NDArray[np.float32]] = []
    recording_ids: list[str] = []
    without_signal: list[str] = []
    removed: dict[str, int] = {}
    freqs: NDArray[np.float64] | None = None
    piece = int(round(measures.SPECTRUM_SECONDS * sfreq))

    for number, recording in enumerate(chosen):
        cluster, fold = clusters[recording.cluster_id], folds[recording.cluster_id]
        band = np.asarray(read_recording(root, recording, band_config), dtype=np.float64)
        center, scale = measures.robust_scale(band)
        scaled = (band - center[:, None]) / scale[:, None]
        model = np.clip(scaled, -clip, clip)
        rms, peak = measures.segment_measures(model, sfreq)
        level_uv = measures.segment_level(rms, scale) * 1e6
        if max_segment_rms is None:
            loud = np.zeros(len(rms), dtype=bool)
        elif min_loud_level_uv is None:
            loud = measures.loud_segments(rms, max_segment_rms)
        else:
            loud = measures.loud_segments(rms, max_segment_rms, level_uv, min_loud_level_uv)
        keep = measures.keep_mask(model.shape[1], loud, sfreq) if loud.any() else None
        if keep is not None and int(keep.sum()) < 2 * piece:
            without_signal.append(recording.recording_id)
            del band, scaled, model
            continue
        index_of_recording = len(recording_ids)
        recording_ids.append(recording.recording_id)

        raw = np.asarray(read_recording(root, recording, raw_config), dtype=np.float64)
        freqs, mean, median = measures.welch_spectra(raw, sfreq, keep=keep)
        quality = measures.spectral_measures(freqs, mean, median)
        quality["flat_share"] = measures.flat_share(raw, sfreq, keep=keep)
        quality["raw_scale"] = measures.robust_scale(raw)[1]
        seconds = raw.shape[1] / sfreq
        del raw
        spectra_mean.append(mean.astype(np.float32))
        spectra_median.append(median.astype(np.float32))
        quality["band_scale"] = scale
        quality.update(measures.amplitude_measures(scaled, clip, keep=keep))
        del scaled

        annotations = _read_annotations(root, recording)
        counts = {label: 0 for label in labels}
        intervals = []
        for row in annotations:
            counts[CLASSES[row.class_code]] += 1
            intervals.append((row.start_seconds, row.stop_seconds, labels.index(CLASSES[row.class_code])))
        segment_rms.append(rms.astype(np.float32))
        segment_peak.append(peak.astype(np.float32))
        segment_marks.append(measures.segment_marks(rms.shape[0], intervals, len(labels)))
        segment_recording.append(np.full(rms.shape[0], index_of_recording, dtype=np.int32))
        segment_start.append((np.arange(rms.shape[0]) * measures.SEGMENT_SECONDS).astype(np.float32))
        segment_loud.append(loud)
        segment_level.append(level_uv.astype(np.float32))

        for index, channel in enumerate(config.channels):
            row_out: dict[str, Any] = {
                "recording_id": recording.recording_id,
                "cluster": cluster,
                "fold": fold,
                "seconds": seconds,
                "kept_seconds": seconds if keep is None else float(keep.sum()) / sfreq,
                "channel": channel,
                "channel_index": index,
            }
            row_out.update({name: float(values[index]) for name, values in quality.items()})
            row_out.update({f"rows_{label}": counts[label] for label in labels})
            recording_rows.append(row_out)

        mine = by_recording.get(recording.recording_id, [])
        in_loud = set()
        for row_out in event_rows(model, mine, channels_of, sfreq, clip, keep):
            if row_out.pop("loud"):
                in_loud.add(row_out["example_id"])
                name = f"{row_out['kind']}:{row_out['label']}"
                removed[name] = removed.get(name, 0) + 1
                continue
            row_out["cluster"], row_out["fold"] = cluster, fold
            event_table.append(row_out)

        shown = [e for e in mine if e["example_id"] in draw_rank and e["example_id"] not in in_loud]
        if shown:
            control_of = {e["source_example_id"]: e for e in mine if e["kind"] == "displaced"}
            wide = read_recording(root, recording, wide_config)
            for example in shown:
                onset = int(example["start_sample"]) + int(round(float(example["onset_offset_samples"])))
                gallery_wide.append(np.asarray(wide[:, onset - before : onset + after], dtype=np.float32))
                gallery_band.append(np.asarray(band[:, onset - before : onset + after], dtype=np.float32))
                control = control_of.get(example["example_id"])
                control_onset = None
                if control is not None and control["example_id"] not in in_loud:
                    control_onset = int(control["start_sample"]) + int(round(float(control["onset_offset_samples"])))
                found = None if control_onset is None else snippet(band, control_onset, before, after)
                gallery_control.append(
                    np.full((band.shape[0], before + after), np.nan, dtype=np.float32) if found is None else found
                )
                gallery_center.append(center)
                gallery_scale.append(scale)
                gallery_rows.append(
                    {
                        "example_id": example["example_id"],
                        "label": example["label"],
                        "recording_id": recording.recording_id,
                        "cluster": cluster,
                        "fold": fold,
                        "onset_seconds": onset / sfreq,
                        "channels": channels_of[example["example_id"]],
                        "draw_rank": draw_rank[example["example_id"]],
                        "has_control": found is not None,
                        "control_onset_seconds": None
                        if found is None or control_onset is None
                        else control_onset / sfreq,
                    }
                )
            del wide
        del band, model
        if (number + 1) % 25 == 0 or number + 1 == len(chosen):
            sys.stderr.write(f"exploration: {number + 1} of {len(chosen)} recordings read\n")

    if freqs is None:
        raise ValueError("the manifest has no training recording to read")
    n_channels, window = len(config.channels), before + after
    output.mkdir(parents=True, exist_ok=False)
    pl.DataFrame(recording_rows).write_parquet(output / "recordings.parquet")
    event_schema: dict[str, Any] = {name: pl.String for name in EVENT_SCHEMA_TEXT}
    event_schema.update({name: pl.Int64 for name in EVENT_SCHEMA_WHOLE})
    event_schema.update(
        {name: pl.Float64 for name in ("onset_seconds", *EVENT_COLUMNS, "energy_context", "clip_share")}
    )
    pl.DataFrame(event_table, schema=event_schema).write_parquet(output / "events.parquet")
    pl.DataFrame(
        gallery_rows,
        schema={
            "example_id": pl.String,
            "label": pl.String,
            "recording_id": pl.String,
            "cluster": pl.Int64,
            "fold": pl.Int64,
            "onset_seconds": pl.Float64,
            "channels": pl.List(pl.Int64),
            "draw_rank": pl.Int64,
            "has_control": pl.Boolean,
            "control_onset_seconds": pl.Float64,
        },
    ).write_parquet(output / "gallery.parquet")
    np.savez_compressed(
        output / "spectra.npz",
        freqs=freqs,
        mean=np.stack(spectra_mean),
        median=np.stack(spectra_median),
        recording_ids=np.array(recording_ids),
    )
    all_loud = np.concatenate(segment_loud)
    np.savez_compressed(
        output / "segments.npz",
        rms=np.concatenate(segment_rms),
        peak=np.concatenate(segment_peak),
        marks=np.concatenate(segment_marks),
        recording=np.concatenate(segment_recording),
        start_seconds=np.concatenate(segment_start),
        loud=all_loud,
        level_uv=np.concatenate(segment_level),
    )
    np.savez_compressed(
        output / "gallery.npz",
        wide=np.stack(gallery_wide) if gallery_wide else np.zeros((0, n_channels, window), dtype=np.float32),
        band=np.stack(gallery_band) if gallery_band else np.zeros((0, n_channels, window), dtype=np.float32),
        control=np.stack(gallery_control) if gallery_control else np.zeros((0, n_channels, window), dtype=np.float32),
        center=np.stack(gallery_center) if gallery_center else np.zeros((0, n_channels)),
        scale=np.stack(gallery_scale) if gallery_scale else np.zeros((0, n_channels)),
    )
    metadata = {
        "manifest": manifest_dir.name,
        "config_hash": manifest.metadata["config_hash"],
        "recordings_read": len(recording_ids),
        "recordings_available": len(training),
        "clusters": len({r.cluster_id for r in chosen if r.recording_id not in without_signal}),
        "rules": {
            "excluded_recordings": sorted(excluded),
            "max_segment_rms": max_segment_rms,
            "min_loud_level_uv": min_loud_level_uv,
            "recordings_without_kept_signal": without_signal,
            "loud_segments": int(all_loud.sum()),
            "loud_share": float(all_loud.mean()) if all_loud.size else 0.0,
            "recordings_with_a_loud_segment": len({int(i) for i in np.concatenate(segment_recording)[all_loud]}),
            "examples_in_loud_segments": dict(sorted(removed.items())),
        },
        "channels": list(config.channels),
        "labels": list(labels),
        "sfreq": sfreq,
        "clip": clip,
        "band_hz": [config.highpass_hz, config.lowpass_hz],
        "wide_hz": list(WIDE_HZ),
        "wide_notch_hz": list(WIDE_NOTCH_HZ),
        "spectrum_seconds": measures.SPECTRUM_SECONDS,
        "segment_seconds": measures.SEGMENT_SECONDS,
        "gallery_before_seconds": GALLERY_BEFORE_SECONDS,
        "gallery_after_seconds": GALLERY_AFTER_SECONDS,
        "gallery_quota": quota,
        "gallery_min_gap_seconds": min_gap,
        "seed": seed,
        "events": len([row for row in event_table if row["kind"] == "event"]),
        "controls": len([row for row in event_table if row["kind"] == "displaced"]),
        "gallery_events": len(gallery_rows),
        "segments": int(sum(block.shape[0] for block in segment_rms)),
    }
    (output / "metadata.json").write_text(json.dumps(_json_safe(metadata), indent=2) + "\n", encoding="utf-8")
    return metadata


# ----------------------------------------------------------------------------------------------------- render


def robust_z(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The distance of every value from the median, in units of 1.4826 times the median absolute deviation.

    NaN stays NaN. When more than half of the values are equal, the deviation is
    zero; the standard deviation then gives the unit, and with no spread at all
    every distance is zero.
    """
    data = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(data)
    out = np.full(data.shape, np.nan)
    if not finite.any():
        return out
    center = float(np.median(data[finite]))
    unit = 1.4826 * float(np.median(np.abs(data[finite] - center)))
    if unit <= 0:
        unit = float(data[finite].std())
    out[finite] = (data[finite] - center) / unit if unit > 0 else 0.0
    return out


def spectrum_summary(freqs: NDArray[np.float64], median: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """One spectrum per recording and its two distances from the other recordings.

    ``trace`` ``(R, F)`` is the mean over the channels of the median spectrum, in
    decibels. ``level`` is its mean in 1 to 45 Hz, and ``shape`` the trace minus
    that level. ``shape_distance`` is the root mean square difference, in 1 to 45 Hz,
    of the shape of a recording and the median shape of all recordings.
    """
    power = np.asarray(median, dtype=np.float64).mean(axis=1)
    trace = 10.0 * np.log10(np.clip(power, 1e-30, None))
    inside = (freqs >= 1.0) & (freqs <= 45.0)
    level = trace[:, inside].mean(axis=1)
    shape = trace - level[:, None]
    middle = np.median(shape, axis=0)
    distance = np.sqrt(((shape - middle[None, :])[:, inside] ** 2).mean(axis=1))
    return {"trace": trace, "level": level, "shape": shape, "middle": middle, "shape_distance": distance}


def compared_values(name: str, values: NDArray[np.float64]) -> NDArray[np.float64]:
    """The values of a quality measure on the scale on which channels are compared (log10 for ``LOG_FLOORS``)."""
    data = np.asarray(values, dtype=np.float64)
    return np.log10(np.clip(data, LOG_FLOORS[name], None)) if name in LOG_FLOORS else data


def channel_outliers(recordings: Any, threshold: float = OUTLIER_Z) -> list[dict[str, Any]]:
    """The channels of recordings that are far from the others in a quality measure.

    ``recordings`` is the table of ``collect`` (one row per recording and channel).
    A measure of ``LOG_FLOORS`` is compared on a log scale. A measure of
    ``TWO_SIDED`` is listed on both sides, and the others on the high side only.
    A row of the result names the recording, the channel, the measure, its value
    and its robust distance. A flat share above zero is always listed.
    """
    rows = []
    for name in QUALITY_COLUMNS:
        values = recordings[name].to_numpy().astype(np.float64)
        distance = robust_z(compared_values(name, values))
        flagged = (np.abs(distance) if name in TWO_SIDED else distance) > threshold
        if name == "flat_share":
            flagged = values > 0
        for index in np.flatnonzero(flagged & np.isfinite(values)):
            rows.append(
                {
                    "recording_id": recordings["recording_id"][int(index)],
                    "cluster": int(recordings["cluster"][int(index)]),
                    "channel": recordings["channel"][int(index)],
                    "measure": name,
                    "value": float(values[index]),
                    "robust_z": float(distance[index]),
                }
            )
    return sorted(rows, key=lambda row: (row["measure"], -abs(row["robust_z"])))


def quantile_summary(values: NDArray[np.float64]) -> dict[str, float | int]:
    """Count and the 5%, 25%, 50%, 75% and 95% quantiles of the finite values."""
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return {"n": 0}
    names = ("q05", "q25", "median", "q75", "q95")
    found = np.quantile(data, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(data.size), **{name: float(value) for name, value in zip(names, found)}}


def peak_aligned(
    model: NDArray[np.float64], channels: list[int], onset: int, second: int, half: int
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """The channel of the peak of one gallery event, with the peak made positive.

    ``model`` ``(C, S)`` is the event in robust units, ``onset`` the first sample
    of its marked interval of ``second`` samples. Returns the whole trace, and the
    ``2 * half + 1`` samples around the peak (``None`` when they leave the window).
    """
    chosen = model[channels, onset : onset + second]
    row, sample = divmod(int(np.argmax(np.abs(chosen))), chosen.shape[1])
    sign = 1.0 if chosen[row, sample] >= 0 else -1.0
    trace = sign * model[channels[row]]
    at = onset + sample
    around = trace[at - half : at + half + 1] if at - half >= 0 and at + half + 1 <= trace.size else None
    return trace, around


def render(source: Path, output: Path, per_page: int = 12, pages: int = 2, top: int = 10) -> dict[str, Any]:
    """Draw the figures of the analysis from a directory of ``collect`` and write them to ``output``.

    Returns the summary record that is also written as ``summary.json``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import polars as pl

    if output.exists():
        raise ValueError("the output must be a new directory")
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    channels, labels, sfreq, clip = metadata["channels"], metadata["labels"], metadata["sfreq"], metadata["clip"]
    recordings = pl.read_parquet(source / "recordings.parquet")
    events = pl.read_parquet(source / "events.parquet")
    gallery = pl.read_parquet(source / "gallery.parquet")
    spectra = np.load(source / "spectra.npz")
    segments = np.load(source / "segments.npz")
    snippets = np.load(source / "gallery.npz")
    output.mkdir(parents=True)
    summary: dict[str, Any] = {"source": source.name, "recordings": metadata["recordings_read"]}
    summary["rules"] = metadata.get("rules")

    def save(figure: Any, name: str) -> None:
        figure.savefig(output / name, dpi=110, bbox_inches="tight")
        plt.close(figure)

    # Spectra of the recordings.
    freqs = spectra["freqs"].astype(np.float64)
    ids = [str(value) for value in spectra["recording_ids"]]
    found = spectrum_summary(freqs, spectra["median"])
    per_recording = recordings.group_by("recording_id").agg(
        pl.col("cluster").first(), *[pl.col(f"rows_{label}").first() for label in labels]
    )
    info = {row["recording_id"]: row for row in per_recording.iter_rows(named=True)}
    shown = (freqs > 0) & (freqs <= 100.0)
    order = np.argsort(-found["shape_distance"])
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    for axis, key, title in (
        (axes[0], "trace", "Median spectrum, mean over the channels (dB re 1 V^2/Hz)"),
        (axes[1], "shape", "The same, minus the level of each recording in 1 to 45 Hz"),
    ):
        axis.plot(freqs[shown], found[key][:, shown].T, color="0.6", linewidth=0.4, alpha=0.5)
        for rank, index in enumerate(order[:top]):
            name = f"{ids[index][:8]} (cluster {info[ids[index]]['cluster']})"
            axis.plot(freqs[shown], found[key][index, shown], linewidth=1.2, color=f"C{rank}", label=name)
        axis.plot(freqs[shown], np.median(found[key], axis=0)[shown], color="black", linewidth=2.0, label="median")
        axis.set_xscale("log")
        axis.set_xlim(0.5, 100.0)
        axis.set_xlabel("Frequency (Hz)")
        axis.set_title(title)
    axes[1].legend(fontsize=7, ncol=2, title=f"The {top} most unusual shapes")
    save(figure, "psd_traces.png")
    level_z = robust_z(found["level"])
    spectrum_rows = [
        {
            "recording_id": ids[index],
            "cluster": info[ids[index]]["cluster"],
            "level_db": float(found["level"][index]),
            "level_robust_z": float(level_z[index]),
            "shape_distance_db": float(found["shape_distance"][index]),
            **{f"rows_{label}": info[ids[index]][f"rows_{label}"] for label in labels},
        }
        for index in order
    ]
    pl.DataFrame(spectrum_rows).write_csv(output / "psd_outliers.csv")
    summary["spectrum"] = {
        "shape_distance_db": quantile_summary(found["shape_distance"]),
        "level_db": quantile_summary(found["level"]),
    }

    groups = {label: [i for i, name in enumerate(ids) if info[name][f"rows_{label}"] > 0] for label in EPILEPTIFORM}
    groups["none of the three"] = [
        i for i, name in enumerate(ids) if not any(info[name][f"rows_{label}"] > 0 for label in EPILEPTIFORM)
    ]
    figure, axis = plt.subplots(figsize=(9, 6))
    for label, members in groups.items():
        if not members:
            continue
        low, middle, high = np.quantile(found["shape"][members], [0.25, 0.5, 0.75], axis=0)
        color = COLORS.get(label, "black")
        axis.plot(freqs[shown], middle[shown], color=color, linewidth=1.6, label=f"{label} ({len(members)} recordings)")
        axis.fill_between(freqs[shown], low[shown], high[shown], color=color, alpha=0.15)
    axis.set_xscale("log")
    axis.set_xlim(0.5, 100.0)
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("dB, minus the level in 1 to 45 Hz")
    axis.set_title("Shape of the spectrum by the classes that a recording holds (median and quartiles)")
    axis.legend()
    save(figure, "psd_by_content.png")

    # Quality measures of every channel of every recording.
    figure, axes = plt.subplots(2, 5, figsize=(22, 8))
    for axis, name in zip(axes.ravel(), QUALITY_COLUMNS):
        compared = compared_values(name, recordings[name].to_numpy().astype(np.float64))
        axis.hist(compared[np.isfinite(compared)], bins=80, color="0.4")
        axis.set_yscale("log")
        axis.set_title(f"{'log10 ' if name in LOG_FLOORS else ''}{name}", fontsize=10)
    figure.suptitle("Quality measures, one value per recording and channel")
    save(figure, "channel_measures.png")
    flagged = channel_outliers(recordings)
    pl.DataFrame(
        flagged,
        schema={
            "recording_id": pl.String,
            "cluster": pl.Int64,
            "channel": pl.String,
            "measure": pl.String,
            "value": pl.Float64,
            "robust_z": pl.Float64,
        },
    ).write_csv(output / "channel_outliers.csv")
    summary["channel_outliers"] = {
        "threshold": OUTLIER_Z,
        "by_measure": {name: sum(row["measure"] == name for row in flagged) for name in QUALITY_COLUMNS},
        "recordings_with_one": len({row["recording_id"] for row in flagged}),
    }

    relative = recordings.with_columns(
        (pl.col("raw_scale").log10() - pl.col("raw_scale").log10().mean().over("recording_id")).alias("relative")
    )
    figure, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    for axis, name, title in (
        (axes[0], "relative", "log10 scale of a channel minus the mean of its recording"),
        (axes[1], "high_share", "Share of the power in 30 to 100 Hz (without the line band)"),
    ):
        data = [relative.filter(pl.col("channel") == channel)[name].drop_nans().to_numpy() for channel in channels]
        axis.boxplot(data, showfliers=True, flierprops={"markersize": 2})
        axis.set_title(title)
    axes[1].set_xticks(range(1, len(channels) + 1))
    axes[1].set_xticklabels(channels, rotation=60)
    save(figure, "channel_profile.png")

    # Segments: energy of marked and unmarked segments, and the loudest recordings.
    # With a rule on loud segments, the figures show the segments that the rule keeps.
    kept_segments = ~segments["loud"] if "loud" in segments.files else np.ones(len(segments["rms"]), dtype=bool)
    rms = segments["rms"].astype(np.float64)[kept_segments]
    marks = segments["marks"].astype(bool)[kept_segments]
    middle_rms = np.median(rms, axis=1) if rms.size else np.zeros(0)
    unmarked = ~marks.any(axis=1)
    figure, axis = plt.subplots(figsize=(10, 6))
    bins = np.linspace(-1.0, math.log10(clip) + 0.05, 90)
    segment_summary: dict[str, Any] = {}
    for label, chosen_rows in [("no mark", unmarked), *[(name, marks[:, i]) for i, name in enumerate(labels)]]:
        values = middle_rms[chosen_rows]
        if values.size == 0:
            continue
        axis.hist(
            np.log10(np.clip(values, 1e-3, None)),
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.4,
            color=COLORS.get(label, "black"),
            label=f"{label} ({values.size} segments)",
        )
        segment_summary[label] = quantile_summary(values)
    reference = middle_rms[unmarked] if unmarked.any() else middle_rms
    if reference.size:
        limit = float(np.quantile(reference, 0.99))
        axis.axvline(math.log10(max(limit, 1e-3)), color="black", linestyle=":", linewidth=1.0)
        segment_summary["share_above_the_99th_percentile_of_unmarked"] = {
            name: float((middle_rms[marks[:, i]] > limit).mean()) if marks[:, i].any() else None
            for i, name in enumerate(labels)
        }
    axis.set_xlabel("log10 of the median over the channels of the segment RMS (robust units)")
    left_out = int((~kept_segments).sum())
    note = f"; {left_out} loud segments left out" if left_out else ""
    axis.set_title(f"Energy of 10 s segments, by the class of the marks inside (dotted: 99% of unmarked){note}")
    axis.legend(fontsize=8)
    save(figure, "segments_by_class.png")
    summary["segments"] = segment_summary

    recording_of = segments["recording"][kept_segments]
    loud_share = np.zeros(len(ids))
    for index in range(len(ids)):
        own = middle_rms[recording_of == index]
        loud_share[index] = float((own > 3.0).mean()) if own.size else 0.0
    loudest = [int(index) for index in np.argsort(-loud_share)[:6] if loud_share[index] > 0]
    if loudest:
        figure, axes = plt.subplots(len(loudest), 1, figsize=(18, 3.2 * len(loudest)), squeeze=False)
        for axis, index in zip(axes[:, 0], loudest):
            rows_here = recording_of == index
            image = np.log10(np.clip(rms[rows_here].T, 1e-2, None))
            drawn = axis.imshow(image, aspect="auto", origin="lower", cmap="magma", vmin=-0.5, vmax=math.log10(clip))
            for i, name in enumerate(labels):
                at = np.flatnonzero(marks[rows_here][:, i])
                axis.plot(at, np.full(at.size, len(channels) + 0.3 + 0.5 * i), "s", markersize=2, color=COLORS[name])
            axis.set_ylim(-0.5, len(channels) + 0.5 * len(labels) + 0.5)
            axis.set_title(
                f"{ids[index][:8]} (cluster {info[ids[index]]['cluster']}): log10 RMS per channel and 10 s segment; "
                f"{100 * loud_share[index]:.0f}% of the segments above 3 units; squares above: marks by class",
                fontsize=9,
            )
            figure.colorbar(drawn, ax=axis, fraction=0.015)
        save(figure, "segments_loudest.png")
    summary["loudest_recordings"] = [
        {"recording_id": ids[index], "cluster": info[ids[index]]["cluster"], "share_above_3": float(loud_share[index])}
        for index in loudest
    ]

    # Event measures against the displaced controls.
    table = events.with_columns(
        (pl.col("energy_marked") / pl.col("energy_context")).alias("energy_share"),
        (pl.col("half_width_seconds") * 1000.0).alias("half_width_ms"),
    )
    shown_measures = ("peak", "half_width_ms", "peak_seconds", "extent", "rank1_share", "energy_share")
    figure, axes = plt.subplots(
        len(shown_measures), len(labels), figsize=(3.6 * len(labels), 2.6 * len(shown_measures))
    )
    event_summary: dict[str, Any] = {}
    for column, label in enumerate(labels):
        event_summary[label] = {}
        for row, name in enumerate(shown_measures):
            axis = axes[row, column]
            logged = name in ("peak", "half_width_ms", "energy_share")
            parts = {}
            for kind in ("displaced", "event"):
                chosen_rows = table.filter((pl.col("label") == label) & (pl.col("kind") == kind))
                values = chosen_rows[name].to_numpy().astype(np.float64)
                values = values[np.isfinite(values)]
                event_summary[label][f"{name}:{kind}"] = quantile_summary(values)
                parts[kind] = np.log10(values[values > 0]) if logged else values
            both = np.concatenate(list(parts.values()))
            if both.size:
                bins = np.linspace(both.min(), max(both.max(), both.min() + 1e-6), 40)
                for kind, color in (("displaced", "0.55"), ("event", COLORS[label])):
                    if parts[kind].size:
                        axis.hist(parts[kind], bins=bins, density=True, histtype="step", linewidth=1.3, color=color)
            if row == 0:
                count = table.filter((pl.col("label") == label) & (pl.col("kind") == "event")).height
                axis.set_title(f"{label} ({count} events)", fontsize=10)
            if column == 0:
                axis.set_ylabel(f"{'log10 ' if logged else ''}{name}", fontsize=9)
            axis.tick_params(labelsize=7)
    figure.suptitle("Events (color) against their displaced controls (gray), study input in robust units", y=1.0)
    save(figure, "event_measures.png")
    summary["events"] = event_summary

    # Galleries: the events as a reader sees them and as a model sees them.
    wide = snippets["wide"].astype(np.float64) * 1e6
    model = np.clip(
        (snippets["band"].astype(np.float64) - snippets["center"][:, :, None]) / snippets["scale"][:, :, None],
        -clip,
        clip,
    )
    before = int(round(metadata["gallery_before_seconds"] * sfreq))
    second = int(round(sfreq))
    rows_of_gallery = list(gallery.iter_rows(named=True))
    time = (np.arange(wide.shape[2]) - before) / sfreq if wide.size else np.zeros(0)
    control = None
    if "control" in snippets.files:
        control = np.clip(
            (snippets["control"].astype(np.float64) - snippets["center"][:, :, None]) / snippets["scale"][:, :, None],
            -clip,
            clip,
        )

    def in_draw_order(label: str, with_channels: bool = False) -> list[int]:
        """The gallery events of a class in the order of the draw, so that the first pages show distinct stretches."""
        found = [
            index
            for index, row in enumerate(rows_of_gallery)
            if row["label"] == label and (row["channels"] or not with_channels)
        ]
        return sorted(found, key=lambda index: (rows_of_gallery[index].get("draw_rank") or 0, index))

    summary["gallery"] = {}
    for label in labels:
        members = in_draw_order(label)
        summary["gallery"][label] = len(members)
        for page in range(pages):
            page_members = members[page * per_page : (page + 1) * per_page]
            if not page_members:
                break
            for view, data, unit in (("wide", wide, "uV"), ("model", model, "units")):
                columns = 3
                lines = math.ceil(len(page_members) / columns)
                figure, axes = plt.subplots(
                    lines, columns, figsize=(8 * columns, 7.5 * lines), squeeze=False, constrained_layout=True
                )
                for axis in axes.ravel():
                    axis.axis("off")
                for axis, index in zip(axes.ravel(), page_members):
                    axis.axis("on")
                    entry = rows_of_gallery[index]
                    block = data[index] - np.median(data[index], axis=1, keepdims=True)
                    if view == "wide":
                        spread = 1.4826 * np.median(np.abs(block), axis=1)
                        step = 8.0 * float(np.median(spread[spread > 0])) if (spread > 0).any() else 1.0
                    else:
                        step = MODEL_ROW_UNITS
                    for channel in range(block.shape[0]):
                        marked = channel in entry["channels"]
                        axis.plot(
                            time,
                            block[channel] - channel * step,
                            color=COLORS[label] if marked else "0.35",
                            linewidth=0.9 if marked else 0.5,
                        )
                    axis.axvspan(0.0, second / sfreq, color="0.85", zorder=0)
                    axis.set_yticks([-channel * step for channel in range(block.shape[0])])
                    axis.set_yticklabels(channels, fontsize=6)
                    axis.set_xlim(time[0], time[-1])
                    axis.set_ylim(-(block.shape[0] + 1) * step, 2 * step)
                    axis.set_title(
                        f"cluster {entry['cluster']}, {entry['recording_id'][:8]}, t = {entry['onset_seconds']:.1f} s, "
                        f"{len(entry['channels'])} marked, row spacing {step:.3g} {unit}",
                        fontsize=8,
                    )
                name = "1 to 70 Hz" if view == "wide" else "study input (band, robust units, clip)"
                figure.suptitle(f"{label}: {name}; marked channels in color, marked second in gray")
                save(figure, f"events_{label}_{view}_{page + 1}.png")

    # Alignment and variety of the epileptiform events.
    half = int(round(0.3 * sfreq))
    lag = (np.arange(2 * half + 1) - half) / sfreq
    figure, axes = plt.subplots(
        len(EPILEPTIFORM), 3, figsize=(20, 4.5 * len(EPILEPTIFORM)), squeeze=False, constrained_layout=True
    )
    alignment: dict[str, Any] = {}
    for line, label in enumerate(EPILEPTIFORM):
        members = in_draw_order(label, with_channels=True)
        whole, around, cluster_of, around_control = [], [], [], []
        for index in members:
            entry = rows_of_gallery[index]
            trace, near = peak_aligned(model[index], entry["channels"], before, second, half)
            whole.append(trace)
            if near is not None:
                around.append(near)
                cluster_of.append(entry["cluster"])
            if control is not None and entry.get("has_control"):
                near = peak_aligned(control[index], entry["channels"], before, second, half)[1]
                if near is not None:
                    around_control.append(near)
        left, middle_axis, right = axes[line]
        if whole:
            stacked = np.stack(whole)
            left.plot(time, stacked.T, color=COLORS[label], linewidth=0.4, alpha=0.4)
            left.plot(time, stacked.mean(axis=0), color="black", linewidth=1.5)
            left.set_xlim(-0.5, 1.5)
        left.set_title(f"{label}: channel of the peak, aligned at the start of the mark ({len(whole)} events)")
        if around:
            near_all = np.stack(around)
            middle_axis.plot(lag, near_all.T, color=COLORS[label], linewidth=0.4, alpha=0.4)
            middle_axis.plot(lag, near_all.mean(axis=0), color="black", linewidth=1.5)
            by_cluster: dict[int, list[NDArray[np.float64]]] = {}
            for cluster, near in zip(cluster_of, around):
                by_cluster.setdefault(int(cluster), []).append(near)
            means = {cluster: np.mean(items, axis=0) for cluster, items in by_cluster.items() if len(items) >= 2}
            for cluster, mean_trace in sorted(means.items()):
                right.plot(lag, mean_trace / max(float(np.abs(mean_trace).max()), 1e-9), linewidth=1.0)
            unit = near_all / np.linalg.norm(near_all, axis=1, keepdims=True).clip(1e-12)
            similarity = unit @ unit.T
            same = np.equal.outer(np.array(cluster_of), np.array(cluster_of))
            off = ~np.eye(len(around), dtype=bool)
            alignment[label] = {
                "events": len(around),
                "clusters": len(set(cluster_of)),
                "mean_peak": float(near_all[:, half].mean()),
                "similarity_same_cluster": quantile_summary(similarity[same & off]),
                "similarity_other_cluster": quantile_summary(similarity[~same]),
            }
            if around_control:
                # The largest value of any signal, aligned, gives a peak. The controls show how much of the
                # mean waveform and of the similarity comes from the alignment alone.
                control_all = np.stack(around_control)
                middle_axis.plot(lag, control_all.mean(axis=0), color="0.45", linewidth=1.5, linestyle="--")
                unit = control_all / np.linalg.norm(control_all, axis=1, keepdims=True).clip(1e-12)
                pairs = (unit @ unit.T)[~np.eye(len(around_control), dtype=bool)]
                alignment[label]["controls"] = len(around_control)
                alignment[label]["mean_peak_of_controls"] = float(control_all[:, half].mean())
                alignment[label]["similarity_of_controls"] = quantile_summary(pairs)
        middle_axis.set_title("Aligned at the peak; black: mean; dashed gray: mean of the displaced controls")
        right.set_title("Mean of each cluster with two or more events, scaled to a peak of 1")
    figure.suptitle("Epileptiform events of the gallery, study input")
    save(figure, "event_alignment.png")
    summary["alignment"] = alignment

    (output / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")
    return summary


# ----------------------------------------------------------------------------------------------------- traces


def traces(
    root: Path,
    manifest_dir: Path,
    output: Path,
    prefixes: list[str],
    at: list[float],
    window_seconds: float,
    count: int,
    max_segment_rms: float,
    min_loud_level_uv: float | None = None,
) -> dict[str, Any]:
    """Store windows of chosen training recordings, to see signal that holds no mark.

    For every recording that a prefix names, the windows start at the times ``at``
    (in seconds). With no time, ``count`` windows are chosen by the energy of the
    study input alone: half around segments that the rule of the loud segments
    leaves out at ``max_segment_rms`` (and ``min_loud_level_uv``, when given), and half
    around segments that it keeps,
    each spread over the recording (``eeg_compare.eda.measures.choose_windows``).
    A window that would leave the recording is moved inside it.

    Writes ``traces.npz`` (the windows in 1 to 70 Hz and in the band of the
    manifest, with the center and the scale of the study input), ``traces.parquet``
    (one row per window), ``overview.npz`` (the RMS of every channel and segment
    of each recording, its loud segments and its marks) and ``metadata.json``.

    Raises
    ------
    ValueError
        If the manifest does not scale every channel by recording with a clip, the
        output exists or lies inside the manifest directory, no prefix is given, a
        prefix does not name one training recording, a recording is shorter than
        a window, or a number is not positive.
    """
    from dataclasses import replace

    import polars as pl

    from eeg_compare.data.annotations import CLASSES
    from eeg_compare.data.dataset import TUEVReader
    from eeg_compare.data.manifest import _read_annotations, load_manifest
    from eeg_compare.data.recordings import read_recording
    from eeg_compare.eda import measures

    if output.exists() or output.resolve().is_relative_to(manifest_dir.resolve()):
        raise ValueError("the output must be a new directory outside the manifest directory")
    if not prefixes or not window_seconds > 0 or not max_segment_rms > 0:
        raise ValueError("the traces need a recording, a positive window and a positive limit")
    if min_loud_level_uv is not None and not min_loud_level_uv > 0:
        raise ValueError("the level of a loud segment must be positive")
    manifest = load_manifest(manifest_dir)
    TUEVReader(root, manifest)  # refuses a manifest of another configuration or runtime
    config = manifest.config.preprocessing
    if (config.normalization, config.normalization_scope) != ("mad", "recording") or config.clip is None:
        raise ValueError("the analysis needs a manifest with the robust scale per recording and a clip")
    clip, sfreq = float(config.clip), float(config.target_sfreq)
    band_config = replace(config, normalization="none", clip=None)
    wide_config = replace(band_config, highpass_hz=WIDE_HZ[0], lowpass_hz=WIDE_HZ[1], notch_hz=WIDE_NOTCH_HZ)
    labels = tuple(CLASSES.values())
    training = sorted(
        (r for r in manifest.recordings if r.official_split == "train" and not r.missing_channels),
        key=lambda recording: recording.recording_id,
    )
    clusters = {name: index for index, name in enumerate(sorted({r.cluster_id for r in training}))}
    named = resolve_recordings(prefixes, [r.recording_id for r in training])
    width, segment = int(round(window_seconds * sfreq)), int(round(measures.SEGMENT_SECONDS * sfreq))

    rows: list[dict[str, Any]] = []
    wide_windows: list[NDArray[np.float32]] = []
    band_windows: list[NDArray[np.float32]] = []
    centers: list[NDArray[np.float64]] = []
    scales: list[NDArray[np.float64]] = []
    overview: dict[str, NDArray[Any]] = {}
    recordings: list[dict[str, Any]] = []
    for recording in (r for r in training if r.recording_id in named):
        band = np.asarray(read_recording(root, recording, band_config), dtype=np.float64)
        if band.shape[1] < width:
            raise ValueError(f"the recording {recording.recording_id[:8]} is shorter than one window")
        center, scale = measures.robust_scale(band)
        model = np.clip((band - center[:, None]) / scale[:, None], -clip, clip)
        rms, _ = measures.segment_measures(model, sfreq)
        if min_loud_level_uv is None:
            loud = measures.loud_segments(rms, max_segment_rms)
        else:
            trace_level = measures.segment_level(rms, scale) * 1e6
            loud = measures.loud_segments(rms, max_segment_rms, trace_level, min_loud_level_uv)
        keep = measures.keep_mask(model.shape[1], loud, sfreq)
        del model
        intervals = [
            (row.start_seconds, row.stop_seconds, labels.index(CLASSES[row.class_code]))
            for row in _read_annotations(root, recording)
        ]
        if at:
            starts = [int(round(seconds * sfreq)) for seconds in at]
        else:
            middle = [index * segment + segment // 2 for index in measures.choose_windows(loud, count)]
            starts = [at_sample - width // 2 for at_sample in middle]
        starts = sorted({min(max(start, 0), band.shape[1] - width) for start in starts})
        wide = read_recording(root, recording, wide_config)
        number = len(recordings)
        for start in starts:
            wide_windows.append(np.asarray(wide[:, start : start + width], dtype=np.float32))
            band_windows.append(np.asarray(band[:, start : start + width], dtype=np.float32))
            centers.append(center)
            scales.append(scale)
            rows.append(
                {
                    "recording_id": recording.recording_id,
                    "recording": number,
                    "cluster": clusters[recording.cluster_id],
                    "start_seconds": start / sfreq,
                    "left_out_share": float((~keep[start : start + width]).mean()),
                }
            )
        overview[f"rms_{number}"] = rms.astype(np.float32)
        overview[f"loud_{number}"] = loud
        overview[f"marks_{number}"] = measures.segment_marks(rms.shape[0], intervals, len(labels))
        recordings.append(
            {
                "recording_id": recording.recording_id,
                "cluster": clusters[recording.cluster_id],
                "seconds": band.shape[1] / sfreq,
                "loud_segments": int(loud.sum()),
                "segments": int(loud.size),
                "windows": len(starts),
            }
        )
        del band, wide
        sys.stderr.write(f"traces: {recording.recording_id[:8]} read, {len(starts)} windows\n")

    if not rows:
        raise ValueError("no window was chosen; give a time with --at")
    output.mkdir(parents=True, exist_ok=False)
    pl.DataFrame(rows).write_parquet(output / "traces.parquet")
    np.savez_compressed(
        output / "traces.npz",
        wide=np.stack(wide_windows),
        band=np.stack(band_windows),
        center=np.stack(centers),
        scale=np.stack(scales),
    )
    np.savez_compressed(output / "overview.npz", **overview)
    metadata = {
        "manifest": manifest_dir.name,
        "config_hash": manifest.metadata["config_hash"],
        "channels": list(config.channels),
        "labels": list(labels),
        "sfreq": sfreq,
        "clip": clip,
        "band_hz": [config.highpass_hz, config.lowpass_hz],
        "wide_hz": list(WIDE_HZ),
        "wide_notch_hz": list(WIDE_NOTCH_HZ),
        "segment_seconds": measures.SEGMENT_SECONDS,
        "window_seconds": window_seconds,
        "max_segment_rms": max_segment_rms,
        "min_loud_level_uv": min_loud_level_uv,
        "times_given": list(at),
        "recordings": recordings,
    }
    (output / "metadata.json").write_text(json.dumps(_json_safe(metadata), indent=2) + "\n", encoding="utf-8")
    return metadata


def render_traces(source: Path, output: Path, columns: int = 2) -> dict[str, Any]:
    """Draw the windows of a directory of ``traces``: for every recording, its overview and its windows.

    The overview is the RMS of every channel and segment, with the loud segments
    and the places of the windows. A window shows all channels; the parts that
    the rule of the loud segments leaves out have a colored background. The row
    spacing of a window follows its own signal and is in its title, so the shape
    is visible in every window and the size is read from the title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import polars as pl

    if output.exists():
        raise ValueError("the output must be a new directory")
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    channels, labels, sfreq, clip = metadata["channels"], metadata["labels"], metadata["sfreq"], metadata["clip"]
    segment = metadata["segment_seconds"]
    table = list(pl.read_parquet(source / "traces.parquet").iter_rows(named=True))
    stored = np.load(source / "traces.npz")
    overview = np.load(source / "overview.npz")
    wide = stored["wide"].astype(np.float64) * 1e6
    model = np.clip(
        (stored["band"].astype(np.float64) - stored["center"][:, :, None]) / stored["scale"][:, :, None], -clip, clip
    )
    output.mkdir(parents=True)
    time = np.arange(wide.shape[2]) / sfreq
    written = []
    for number, recording in enumerate(metadata["recordings"]):
        members = [index for index, row in enumerate(table) if row["recording"] == number]
        rms = overview[f"rms_{number}"].astype(np.float64)
        loud = overview[f"loud_{number}"].astype(bool)
        marks = overview[f"marks_{number}"].astype(bool)
        lines = math.ceil(len(members) / columns)
        for view, data, unit in (("wide", wide, "uV"), ("model", model, "units")):
            figure = plt.figure(figsize=(11 * columns, 3.2 + 6.5 * lines), constrained_layout=True)
            grid = figure.add_gridspec(lines + 1, columns, height_ratios=[1.0] + [2.2] * lines)
            top = figure.add_subplot(grid[0, :])
            image = np.log10(np.clip(rms.T, 1e-2, None))
            drawn = top.imshow(image, aspect="auto", origin="lower", cmap="magma", vmin=-0.5, vmax=math.log10(clip))
            rows_above = len(channels) + 0.3
            limit = rows_above + 0.6 * (len(labels) + 3)
            top.plot(np.flatnonzero(loud), np.full(int(loud.sum()), rows_above), "s", markersize=2, color="#c0392b")
            for i, name in enumerate(labels):
                found = np.flatnonzero(marks[:, i])
                top.plot(found, np.full(found.size, rows_above + 0.6 * (i + 1)), "s", markersize=2, color=COLORS[name])
            for place, index in enumerate(members):
                start = table[index]["start_seconds"] / segment - 0.5
                top.axvline(start, color="white", linewidth=0.8)
                top.text(start, limit - 0.1, " " + chr(ord("a") + place % 26), fontsize=9, ha="left", va="top")
            top.set_ylim(-0.5, limit)
            top.set_title(
                f"{recording['recording_id'][:8]} (cluster {recording['cluster']}), {recording['seconds']:.0f} s: "
                f"log10 RMS per channel and 10 s segment; first row of squares: the {recording['loud_segments']} "
                f"loud segments; rows above: marks by class; letters: the windows below",
                fontsize=10,
            )
            figure.colorbar(drawn, ax=top, fraction=0.012)
            for place, index in enumerate(members):
                axis = figure.add_subplot(grid[1 + place // columns, place % columns])
                entry = table[index]
                block = data[index] - np.median(data[index], axis=1, keepdims=True)
                spread = 1.4826 * np.median(np.abs(block), axis=1)
                step = 8.0 * float(np.median(spread[spread > 0])) if (spread > 0).any() else 1.0
                for channel in range(block.shape[0]):
                    axis.plot(time, block[channel] - channel * step, color="0.25", linewidth=0.5)
                first = int(math.floor(entry["start_seconds"] / segment))
                last = int(math.floor((entry["start_seconds"] + time[-1]) / segment))
                for part in range(first, min(last, len(loud) - 1) + 1):
                    if loud[part]:
                        begin = part * segment - entry["start_seconds"]
                        axis.axvspan(max(begin, 0.0), min(begin + segment, time[-1]), color="#f5b7b1", zorder=0)
                axis.set_yticks([-channel * step for channel in range(block.shape[0])])
                axis.set_yticklabels(channels, fontsize=6)
                axis.set_xlim(time[0], time[-1])
                axis.set_ylim(-(block.shape[0] + 1) * step, 2 * step)
                axis.set_title(
                    f"window {chr(ord('a') + place % 26)}: from {entry['start_seconds']:.0f} s; "
                    f"{100 * entry['left_out_share']:.0f}% left out by the rule (colored); row spacing {step:.3g} {unit}",
                    fontsize=9,
                )
            name = "1 to 70 Hz" if view == "wide" else "study input (band, robust units, clip)"
            figure.suptitle(f"Windows of one recording: {name}")
            file_name = f"traces_{recording['recording_id'][:8]}_{view}.png"
            figure.savefig(output / file_name, dpi=110, bbox_inches="tight")
            plt.close(figure)
            written.append(file_name)
    return {"recordings": len(metadata["recordings"]), "windows": len(table), "figures": written}


# ------------------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """Run ``collect``, ``render``, ``traces`` or ``render-traces``; return 0 on success and 2 on an error."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("collect", help="Read the training recordings and write tables and arrays (HPC)")
    first.add_argument("--root", type=Path, required=True, help="Folder that holds the official directories")
    first.add_argument("--manifest", type=Path, required=True, help="A completed manifest directory")
    first.add_argument("--output", type=Path, required=True, help="New directory, outside the manifest")
    first.add_argument("--limit", type=int, default=0, help="Recordings to read; 0 reads all")
    first.add_argument("--events-per-class", type=int, default=EVENTS_PER_CLASS, help="Gallery events of a class")
    first.add_argument("--spike-events", type=int, default=SPIKE_EVENTS, help="Gallery events of the spike class")
    first.add_argument("--seed", type=int, default=0, help="Seed of the gallery draw")
    first.add_argument(
        "--exclude-recording", action="append", default=[], help="Prefix of the ID of a recording to leave out"
    )
    first.add_argument(
        "--max-segment-rms", type=float, default=None, help="Leave out 10 s segments above this median channel RMS"
    )
    first.add_argument(
        "--min-loud-level-uv", type=float, default=None, help="A loud segment must also be above this level (uV)"
    )
    second = commands.add_parser("render", help="Draw the figures from a directory of collect (no signal)")
    second.add_argument("--input", type=Path, required=True, help="A directory that collect wrote")
    second.add_argument("--output", type=Path, required=True, help="New directory for the figures")
    second.add_argument("--per-page", type=int, default=12, help="Events on a gallery page")
    second.add_argument("--pages", type=int, default=2, help="Gallery pages of a class")
    second.add_argument("--top", type=int, default=10, help="Unusual spectra to draw in color")
    third = commands.add_parser("traces", help="Store windows of chosen recordings, also where no mark is (HPC)")
    third.add_argument("--root", type=Path, required=True, help="Folder that holds the official directories")
    third.add_argument("--manifest", type=Path, required=True, help="A completed manifest directory")
    third.add_argument("--output", type=Path, required=True, help="New directory, outside the manifest")
    third.add_argument("--recording", action="append", default=[], help="Prefix of the ID of a recording to show")
    third.add_argument("--at", type=float, action="append", default=[], help="Start of a window in seconds")
    third.add_argument("--window-seconds", type=float, default=TRACE_SECONDS, help="Length of a window")
    third.add_argument("--count", type=int, default=TRACE_WINDOWS, help="Windows of a recording when no time is given")
    third.add_argument("--max-segment-rms", type=float, default=3.0, help="Limit of the rule of the loud segments")
    third.add_argument(
        "--min-loud-level-uv", type=float, default=None, help="A loud segment must also be above this level (uV)"
    )
    fourth = commands.add_parser("render-traces", help="Draw the windows of a directory of traces (no signal)")
    fourth.add_argument("--input", type=Path, required=True, help="A directory that traces wrote")
    fourth.add_argument("--output", type=Path, required=True, help="New directory for the figures")
    args = parser.parse_args(argv)
    try:
        if args.command == "collect":
            metadata = collect(
                args.root,
                args.manifest,
                args.output,
                args.limit,
                args.events_per_class,
                args.spike_events,
                args.seed,
                args.exclude_recording,
                args.max_segment_rms,
                args.min_loud_level_uv,
            )
            sys.stdout.write(json.dumps(_json_safe(metadata), indent=2) + "\n")
        elif args.command == "traces":
            metadata = traces(
                args.root,
                args.manifest,
                args.output,
                args.recording,
                args.at,
                args.window_seconds,
                args.count,
                args.max_segment_rms,
                args.min_loud_level_uv,
            )
            sys.stdout.write(json.dumps(_json_safe(metadata), indent=2) + "\n")
        elif args.command == "render-traces":
            done = render_traces(args.input, args.output)
            sys.stdout.write(f"{len(done['figures'])} figures written to {args.output}; {done['windows']} windows\n")
        else:
            summary = render(args.input, args.output, args.per_page, args.pages, args.top)
            sys.stdout.write(f"figures written to {args.output}; {summary['recordings']} recordings\n")
    except (OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"Exploration failed: {error}\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
