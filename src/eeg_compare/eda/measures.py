"""Measures of recordings, segments and events for the exploratory analysis of TUEV.

Every function takes arrays and returns arrays or numbers. Nothing here reads a
file, fits a model or uses a class label to change a value. NumPy and SciPy only,
so the functions also run where a copied result is read.

Levels:

- recording and channel: the spectrum and its shape, the share of flat time, the
  tails of the amplitude (``welch_spectra``, ``spectral_measures``, ``flat_share``,
  ``amplitude_measures``);
- segment: the energy of every channel in consecutive segments
  (``segment_measures``, ``segment_marks``);
- event: the peak, its time, its width, its spatial extent and its energy in the
  marked interval (``event_measures``).

"Robust units" are the units of the study input: a channel minus its lower median,
divided by 1.4826 times its median absolute deviation over the recording.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal, stats

FloatArray = NDArray[np.floating[Any]]

SPECTRUM_SECONDS = 2.0
SEGMENT_SECONDS = 10.0
FLAT_SECONDS = 1.0
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}
BROAD_HZ = (1.0, 100.0)
LINE_HZ = (58.0, 62.0)
SLOPE_HZ = (2.0, 30.0)
LARGE_UNITS = 20.0

__all__ = [
    "BANDS",
    "amplitude_measures",
    "band_power",
    "choose_windows",
    "event_measures",
    "flat_share",
    "keep_mask",
    "loud_segments",
    "robust_scale",
    "sample_events",
    "segment_level",
    "segment_marks",
    "segment_measures",
    "spectral_measures",
    "welch_spectra",
]


def _matrix(data: FloatArray, name: str) -> NDArray[np.float64]:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError(f"{name} needs (channels, nonempty samples) data")
    return values


def _ratio(above: NDArray[np.float64], below: NDArray[np.float64]) -> NDArray[np.float64]:
    """``above / below``, with NaN where ``below`` is not positive."""
    out = np.full(np.broadcast(above, below).shape, np.nan, dtype=np.float64)
    np.divide(above, below, out=out, where=below > 0)
    return out


def robust_scale(data: FloatArray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The center ``(C,)`` and the scale ``(C,)`` of the study input for ``(C, S)`` data.

    The center is the lower median. The scale is 1.4826 times the lower median of
    the absolute deviations, with a floor of 1% of the standard deviation and of
    1e-12, as in ``eeg_compare.data.recordings.normalize_signal``.
    """
    values = _matrix(data, "the scale")
    middle = (values.shape[-1] - 1) // 2
    center = np.partition(values, middle, axis=-1)[:, middle]
    centered = values - center[:, None]
    mad = np.partition(np.abs(centered), middle, axis=-1)[:, middle] * 1.4826
    return center, np.maximum(mad, 0.01 * centered.std(axis=-1)).clip(1e-12)


def _median_bias(count: int) -> float:
    """The bias of the median of ``count`` periodograms against their mean, as SciPy corrects it."""
    twice = 2.0 * np.arange(1.0, (count - 1) // 2 + 1)
    return float(1.0 + np.sum(1.0 / (twice + 1.0) - 1.0 / twice))


def welch_spectra(
    data: FloatArray, sfreq: float, seconds: float = SPECTRUM_SECONDS, keep: NDArray[np.bool_] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The frequencies ``(F,)`` and the mean and the median Welch spectrum ``(C, F)`` of ``(C, S)`` data.

    Pieces of ``seconds`` with a Hann window and half overlap; the mean of every
    piece is removed. The median spectrum (with SciPy's bias correction) is not
    moved by a few loud pieces, and the mean spectrum is. Their ratio shows how
    much of the power comes from short loud stretches.

    With ``keep`` (one value per sample), only the pieces whose samples are all
    kept enter the two spectra. The pieces are the same as without it.

    Raises
    ------
    ValueError
        If the data are shorter than one piece, ``keep`` has another length, or no piece is kept.
    """
    values = _matrix(data, "the spectrum")
    piece = int(round(seconds * sfreq))
    if piece < 2 or values.shape[1] < piece:
        raise ValueError("the spectrum needs at least one piece of the signal")
    if keep is None:
        freqs, mean = signal.welch(
            values, fs=sfreq, window="hann", nperseg=piece, noverlap=piece // 2, detrend="constant", average="mean"
        )
        _, median = signal.welch(
            values, fs=sfreq, window="hann", nperseg=piece, noverlap=piece // 2, detrend="constant", average="median"
        )
        return np.asarray(freqs, dtype=np.float64), np.asarray(mean, dtype=np.float64), np.asarray(median, np.float64)
    kept = np.asarray(keep, dtype=bool)
    if kept.shape != (values.shape[1],):
        raise ValueError("the spectrum needs one keep value per sample")
    freqs, _, power = signal.spectrogram(
        values,
        fs=sfreq,
        window="hann",
        nperseg=piece,
        noverlap=piece // 2,
        detrend="constant",
        scaling="density",
        mode="psd",
    )
    starts = np.arange(power.shape[-1]) * (piece - piece // 2)
    dropped = np.concatenate([[0], np.cumsum(~kept)])
    whole = dropped[starts + piece] == dropped[starts]
    if not whole.any():
        raise ValueError("the spectrum has no kept piece")
    chosen = np.asarray(power, dtype=np.float64)[..., whole]
    median = np.median(chosen, axis=-1) / _median_bias(chosen.shape[-1])
    return np.asarray(freqs, dtype=np.float64), chosen.mean(axis=-1), median


def band_power(freqs: FloatArray, psd: FloatArray, low: float, high: float) -> NDArray[np.float64]:
    """The power of ``psd`` ``(..., F)`` in ``low <= f < high``: the sum of the bins times their width."""
    grid = np.asarray(freqs, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("the power needs a frequency grid of two or more bins")
    chosen = (grid >= low) & (grid < high)
    return np.asarray(psd, dtype=np.float64)[..., chosen].sum(axis=-1) * float(grid[1] - grid[0])


def spectral_measures(freqs: FloatArray, mean: FloatArray, median: FloatArray) -> dict[str, NDArray[np.float64]]:
    """Shape measures ``(C,)`` of the spectra ``(C, F)`` of a recording.

    - ``level``: the power of the median spectrum in 1 to 100 Hz;
    - ``line_share``: the share of that power in 58 to 62 Hz (mains interference);
    - ``drift_share``: the share of the power below 100 Hz that lies below 1 Hz;
    - ``high_share``: the share of ``level`` in 30 to 100 Hz without the line band (muscle activity);
    - ``burst_ratio``: mean over median spectrum, as power in 1 to 30 Hz (1 for a steady signal);
    - ``slope``: the slope of log10 power on log10 frequency in 2 to 30 Hz;
    - ``rel_<band>``: the share of the 1 to 45 Hz power in every band of ``BANDS``.

    A channel with no power gives NaN.
    """
    grid = np.asarray(freqs, dtype=np.float64)
    steady = np.asarray(median, dtype=np.float64)
    level = band_power(grid, steady, *BROAD_HZ)
    line = band_power(grid, steady, *LINE_HZ)
    out = {
        "level": level,
        "line_share": _ratio(line, level),
        "drift_share": _ratio(band_power(grid, steady, 0.0, 1.0), band_power(grid, steady, 0.0, BROAD_HZ[1])),
        "high_share": _ratio(band_power(grid, steady, 30.0, BROAD_HZ[1]) - line, level),
        "burst_ratio": _ratio(band_power(grid, mean, 1.0, 30.0), band_power(grid, steady, 1.0, 30.0)),
    }
    chosen = (grid >= SLOPE_HZ[0]) & (grid <= SLOPE_HZ[1])
    slope = np.full(steady.shape[0], np.nan)
    if int(chosen.sum()) >= 2:
        x = np.log10(grid[chosen])
        x = x - x.mean()
        for channel in range(steady.shape[0]):
            values = steady[channel, chosen]
            if (values > 0).all():
                slope[channel] = float((x * np.log10(values)).sum() / (x * x).sum())
    out["slope"] = slope
    inside = band_power(grid, steady, 1.0, 45.0)
    for name, (low, high) in BANDS.items():
        out[f"rel_{name}"] = _ratio(band_power(grid, steady, low, high), inside)
    return out


def flat_share(
    data: FloatArray, sfreq: float, seconds: float = FLAT_SECONDS, keep: NDArray[np.bool_] | None = None
) -> NDArray[np.float64]:
    """The share ``(C,)`` of the windows of ``seconds`` in which a channel does not change at all.

    With ``keep`` (one value per sample), only the windows whose samples are all kept
    count; with no such window the share is NaN.
    """
    values = _matrix(data, "the flat share")
    width = int(round(seconds * sfreq))
    count = values.shape[1] // width if width > 0 else 0
    if count == 0:
        raise ValueError("the flat share needs at least one window of the signal")
    windows = values[:, : count * width].reshape(values.shape[0], count, width)
    flat = np.ptp(windows, axis=-1) == 0
    if keep is None:
        return flat.mean(axis=-1)
    whole = np.asarray(keep, dtype=bool)[: count * width].reshape(count, width).all(axis=-1)
    return flat[:, whole].mean(axis=-1) if whole.any() else np.full(values.shape[0], np.nan)


def amplitude_measures(
    scaled: FloatArray, clip: float, keep: NDArray[np.bool_] | None = None
) -> dict[str, NDArray[np.float64]]:
    """Tail measures ``(C,)`` of a recording in robust units, before the clip.

    ``share_large`` is the share of samples beyond 20 units, ``share_at_clip`` the
    share that the clip of the study changes, ``max_abs`` the largest value, and
    ``kurtosis`` the kurtosis (3 for a normal distribution; NaN for a flat channel).
    With ``keep`` (one value per sample), only the kept samples count.
    """
    values = _matrix(scaled, "the amplitude")
    if keep is not None:
        values = _matrix(values[:, np.asarray(keep, dtype=bool)], "the kept amplitude")
    size = np.abs(values)
    return {
        "share_large": (size > LARGE_UNITS).mean(axis=-1),
        "share_at_clip": (size >= clip).mean(axis=-1),
        "max_abs": size.max(axis=-1),
        "kurtosis": np.asarray(stats.kurtosis(values, axis=-1, fisher=False, bias=True), dtype=np.float64),
    }


def segment_measures(
    data: FloatArray, sfreq: float, seconds: float = SEGMENT_SECONDS
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The root mean square and the largest absolute value ``(segments, C)`` of consecutive segments.

    A rest shorter than one segment at the end of the recording is left out; a
    recording shorter than one segment gives arrays with no row.
    """
    values = _matrix(data, "the segments")
    width = int(round(seconds * sfreq))
    if width < 1:
        raise ValueError("a segment needs at least one sample")
    count = values.shape[1] // width
    windows = values[:, : count * width].reshape(values.shape[0], count, width)
    return np.sqrt((windows**2).mean(axis=-1)).T, np.abs(windows).max(axis=-1, initial=0.0).T


def segment_marks(
    count: int, intervals: Sequence[tuple[float, float, int]], n_classes: int, seconds: float = SEGMENT_SECONDS
) -> NDArray[np.bool_]:
    """For ``count`` segments, the classes ``(count, n_classes)`` that have a mark inside the segment.

    ``intervals`` holds ``(start, stop, class index)`` in seconds.
    """
    marks = np.zeros((count, n_classes), dtype=bool)
    for start, stop, index in intervals:
        first = max(int(math.floor(start / seconds)), 0)
        last = min(int(math.ceil(stop / seconds)), count)
        if first < last:
            marks[first:last, index] = True
    return marks


def segment_level(rms: FloatArray, scale: FloatArray) -> NDArray[np.float64]:
    """The level ``(segments,)`` of every segment in the unit of ``scale``.

    ``rms`` ``(segments, C)`` is the RMS of the study input in robust units, and
    ``scale`` ``(C,)`` the scale of every channel. Their product is the RMS of a
    channel in the unit of the signal; the level is its median over the channels.
    Two recordings can be compared by this level, and not by the robust units.
    """
    values = np.asarray(rms, dtype=np.float64)
    factors = np.asarray(scale, dtype=np.float64)
    if values.ndim != 2 or factors.shape != (values.shape[1],):
        raise ValueError("the level needs (segments, channels) values and one scale per channel")
    if values.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(np.median(values * factors[None, :], axis=1), dtype=np.float64)


def loud_segments(
    rms: FloatArray, limit: float, level: FloatArray | None = None, min_level: float | None = None
) -> NDArray[np.bool_]:
    """The segments whose median over the channels of the RMS ``(segments, C)`` is above ``limit``.

    The median over the channels asks for a stretch that is loud on half of the
    channels or more. One loud channel does not make a segment loud. The rule uses
    the energy of the study input only, and no annotation.

    The robust units compare a segment with its own recording. In a recording that
    is almost flat for a long time, an ordinary signal is then "loud". With ``level``
    (one value per segment, ``segment_level``) and ``min_level``, a segment is loud
    only if its level is also above ``min_level``.

    Raises
    ------
    ValueError
        If only one of ``level`` and ``min_level`` is given, or ``level`` has another length.
    """
    values = np.asarray(rms, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("the loud segments need (segments, channels) values")
    if (level is None) != (min_level is None):
        raise ValueError("the level of the segments and its limit come together")
    if values.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    loud = np.median(values, axis=1) > limit
    if level is not None and min_level is not None:
        levels = np.asarray(level, dtype=np.float64)
        if levels.shape != loud.shape:
            raise ValueError("the loud segments need one level per segment")
        loud &= levels > min_level
    return np.asarray(loud, dtype=bool)


def keep_mask(
    n_samples: int, loud: NDArray[np.bool_], sfreq: float, seconds: float = SEGMENT_SECONDS
) -> NDArray[np.bool_]:
    """One value per sample: ``False`` inside a loud segment, ``True`` elsewhere.

    The rest at the end of a recording, which is shorter than one segment and has
    no value of the rule, is kept.
    """
    width = int(round(seconds * sfreq))
    keep = np.ones(n_samples, dtype=bool)
    for index in np.flatnonzero(np.asarray(loud, dtype=bool)):
        keep[int(index) * width : (int(index) + 1) * width] = False
    return keep


def choose_windows(loud: NDArray[np.bool_], count: int) -> list[int]:
    """Segments of a recording to look at: half from the loud ones and half from the others, spread over time.

    Each group gives the segments at evenly spaced places of its own list, so the
    choice follows the time of the recording and nothing else. When a group has
    too few segments, the other group fills the count. The result is sorted.

    Raises
    ------
    ValueError
        If the count is not positive.
    """
    if count < 1:
        raise ValueError("the number of windows must be positive")
    flags = np.asarray(loud, dtype=bool)
    groups = [np.flatnonzero(flags), np.flatnonzero(~flags)]
    wanted = [count // 2, count - count // 2]
    for index in (0, 1):
        missing = wanted[index] - len(groups[index])
        if missing > 0:
            wanted[index] -= missing
            wanted[1 - index] += missing
    chosen: set[int] = set()
    for group, number in zip(groups, wanted):
        number = min(number, len(group))
        if number > 0:
            places = np.unique(np.round(np.linspace(0, len(group) - 1, number)).astype(int))
            chosen.update(int(group[place]) for place in places)
    return sorted(chosen)


def event_measures(window: FloatArray, marked: Sequence[int], sfreq: float) -> dict[str, float]:
    """Measures of one marked interval, from its samples ``(C, S)`` in robust units and its marked channels.

    - ``peak``: the largest absolute value on the marked channels; ``peak_sign`` is its sign,
      ``peak_channel`` its channel and ``peak_seconds`` its time from the start of the interval;
    - ``half_width_seconds``: the time around the peak in which that channel keeps the sign of the
      peak and at least half of its size;
    - ``range``: the largest difference of maximum and minimum of a marked channel;
    - ``line_length``: the sum of the absolute sample differences, as a mean over the marked channels;
    - ``extent``: the channels (marked or not) whose largest absolute value is at least half of the peak;
    - ``rank1_share``: the share of the energy of the interval, with the mean of every channel
      removed, that one spatial pattern times one waveform explains (1 for a rank-1 event);
    - ``energy_marked`` and ``energy_second``: the sum of squares on the marked and on all channels.

    Raises
    ------
    ValueError
        If the interval has fewer than two samples, or no or an unknown marked channel.
    """
    values = _matrix(window, "an event")
    channels = [int(channel) for channel in marked]
    if values.shape[1] < 2 or not channels or min(channels) < 0 or max(channels) >= values.shape[0]:
        raise ValueError("an event needs two or more samples and marked channels of the data")
    chosen = values[channels]
    row, sample = divmod(int(np.argmax(np.abs(chosen))), values.shape[1])
    peak = float(chosen[row, sample])
    sign = 1.0 if peak >= 0 else -1.0
    above = sign * chosen[row] >= 0.5 * abs(peak)
    first = last = sample
    while first > 0 and above[first - 1]:
        first -= 1
    while last + 1 < values.shape[1] and above[last + 1]:
        last += 1
    centered = values - values.mean(axis=1, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = float((singular**2).sum())
    return {
        "peak": abs(peak),
        "peak_sign": sign,
        "peak_channel": float(channels[row]),
        "peak_seconds": sample / sfreq,
        "half_width_seconds": (last - first + 1) / sfreq if peak != 0 else float("nan"),
        "range": float(np.ptp(chosen, axis=1).max()),
        "line_length": float(np.abs(np.diff(chosen, axis=1)).sum(axis=1).mean()),
        "extent": float((np.abs(values).max(axis=1) >= 0.5 * abs(peak)).sum()) if peak != 0 else 0.0,
        "rank1_share": float(singular[0] ** 2 / energy) if energy > 0 else float("nan"),
        "energy_marked": float((chosen**2).sum()),
        "energy_second": float((values**2).sum()),
    }


def _order(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def sample_events(
    events: Sequence[tuple[str, str, str]],
    quota: Mapping[str, int],
    seed: int = 0,
    place: Mapping[str, tuple[str, float]] | None = None,
    min_gap: float = 0.0,
) -> list[str]:
    """A fixed draw of events for a gallery, balanced over the clusters of every class.

    ``events`` holds ``(event ID, class, cluster)``. For a class, the clusters take
    turns in a fixed pseudo-random order: one event of every cluster, then a second
    one, until the quota of the class is full or the class has no event left. So a
    cluster with many events does not fill the gallery, and the choice does not
    depend on how an event looks.

    Events come in runs: several marks of one class within a few seconds. With
    ``place`` (the recording and the time in seconds of every event) and a positive
    ``min_gap``, the draw has two passes. The first pass takes only events that are
    at least ``min_gap`` seconds from every event of their class and recording that
    it took before, so the first events of the draw show different stretches of
    signal. The second pass fills the rest of the quota without that rule.

    Returns
    -------
    list[str]
        The chosen event IDs, by class in sorted order and then in the order of the draw.
    """
    grouped: dict[str, dict[str, list[str]]] = {}
    for event_id, label, cluster in events:
        grouped.setdefault(label, {}).setdefault(str(cluster), []).append(event_id)
    chosen: list[str] = []
    for label in sorted(grouped):
        limit = int(quota.get(label, 0))
        clusters = sorted(grouped[label], key=lambda cluster: _order(seed, f"{label}:{cluster}"))
        queues = [sorted(grouped[label][cluster], key=lambda event_id: _order(seed, event_id)) for cluster in clusters]
        picked: list[str] = []
        if place is not None and min_gap > 0:
            taken: dict[str, list[float]] = {}
            found = True
            while len(picked) < limit and found:
                found = False
                for queue in queues:
                    if len(picked) >= limit:
                        break
                    for index, event_id in enumerate(queue):
                        recording, at = place[event_id]
                        if all(abs(at - other) >= min_gap for other in taken.get(recording, ())):
                            picked.append(queue.pop(index))
                            taken.setdefault(recording, []).append(at)
                            found = True
                            break
        while len(picked) < limit and any(queues):
            for queue in queues:
                if queue and len(picked) < limit:
                    picked.append(queue.pop(0))
        chosen.extend(picked)
    return chosen
