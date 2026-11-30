"""The last step: the three methods on both targets, each with its start as the null (protocol, section 21).

======  =========  ================  =================================================
Method  Cell       Its start         Tokens
======  =========  ================  =================================================
[1]     ``S1-L2``  ``S1-frozen-data``  one per channel and window, cosine
[2]     ``SF-L1``  ``SF-start``        one per window, cosine
[4]     ``SR-L5``  ``SR-start``        one per window, by the amplitude of the adapter
======  =========  ================  =================================================

One run takes these arms and the spectral control through the six-class task
of the slice and through the recording test. ``S1-L2`` and its start are those
of the slice. The two multichannel cells share one draw of ``K * D`` windows:
``SF-start`` is its first ``K`` windows, and ``SR-start`` is the separable
start that the retained patch initialization builds from all of them.

The run is stored fold by fold, as the run of step 3. ``measure_final`` and
``evaluate_final`` need NumPy and Polars only.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import polars as pl

from eeg_compare.slice.decide import HEADS, _pairs, _Scores
from eeg_compare.slice.detect import PAIR_READOUTS, read_detection
from eeg_compare.slice.report import RunData, _table

__all__ = [
    "BUDGET_SHARE",
    "CLASSES",
    "FINAL_ARMS",
    "METHODS",
    "SLICE_MARGIN",
    "evaluate_final",
    "final_fold",
    "measure_final",
    "render_final",
    "residual_shares",
    "run_final",
]

METHODS = {"[1]": ("S1-L2", "S1-frozen-data"), "[2]": ("SF-L1", "SF-start"), "[4]": ("SR-L5", "SR-start")}
FINAL_ARMS = ("spectral", *(arm for pair in METHODS.values() for arm in pair))
CLASSES = ("spsw", "gped")
BUDGET_SHARE = 0.95
SLICE_MARGIN = 0.033
SCHEMA_VERSION = 1


def residual_shares(residuals: Sequence[float]) -> dict[str, float | None]:
    """The residual of a gradient fit after its first pass, at three quarters of its passes and after its last pass.

    A residual is the share of the signal power that a pass over the training
    segments leaves. ``share`` is the decrease from the first pass to three
    quarters of the passes, over the decrease from the first pass to the last.
    A share near 1 says that the last quarter changed little. It is ``None``
    for a fit of fewer than four passes, or when the residual did not decrease.
    """
    values = [float(value) for value in residuals]
    first, late, last = values[0], values[math.ceil(0.75 * len(values)) - 1], values[-1]
    share = (first - late) / (first - last) if len(values) >= 4 and first > last else None
    return {"residual_first": first, "residual_three_quarters": late, "residual_last": last, "share": share}


@contextmanager
def _deterministic() -> Iterator[None]:
    """Ask Torch for deterministic algorithms inside the block, and restore its settings after it."""
    import torch

    enabled, warn_only = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn


def _sets(
    study: Any, prepared: Any, control_spectral: dict[str, Any], settings: Any, fold: int, record: dict[str, Any]
) -> Iterator[tuple[str, int, dict[str, tuple[Any, Any]]]]:
    """The features of every arm and seed of a fold: ``(arm, seed, {readout: (events, controls)})``."""
    import torch

    from eeg_compare.cells.api import Budget, Geometry, fit_cell, frozen_cell, start_atoms
    from eeg_compare.cells.common import CellAtoms
    from eeg_compare.device import resolve_device
    from eeg_compare.slice.features import cell_tokens, count_features, model_tokens
    from eeg_compare.slice.runner import _seed, _valid_start
    from eeg_compare.slice.study import fold_interval_rows

    readouts = {name: prepared.readouts[name] for name in PAIR_READOUTS}
    device = resolve_device(settings.device)
    yield "spectral", 0, {name: (prepared.spectral[name], control_spectral[name]) for name in PAIR_READOUTS}

    def counts(arm: str, tokens: tuple[Any, Any], n_atoms: int) -> dict[str, tuple[Any, Any]]:
        found = {}
        for name, readout in readouts.items():
            events = count_features(tokens[0], readout.windows, n_atoms)
            controls = count_features(tokens[1], readout.windows, n_atoms)
            sums = np.concatenate([events.sum(axis=1), controls.sum(axis=1)])
            for label in (name, "displaced") if name == "full" else (name,):
                record["counts"].append(
                    {
                        "arm": arm,
                        "readout": label,
                        "tokens_per_context": len(readout.windows) * int(tokens[0].shape[2]),
                        "sum_min": float(sums.min()),
                        "sum_max": float(sums.max()),
                    }
                )
            found[name] = (events, controls)
        return found

    def both(encode: Any) -> tuple[Any, Any]:
        return encode(study.contexts), encode(study.controls)

    n_atoms, atom_len, pool_len = settings.n_atoms, settings.atom_len, settings.pool_len
    intervals = study.interval_signals[torch.from_numpy(fold_interval_rows(study, fold))]
    single = Geometry(n_atoms, atom_len, pool_len, 1)
    multi = Geometry(n_atoms, atom_len, pool_len, settings.n_projections)
    alternating = Budget(max_passes=settings.max_passes, tol=settings.tol)
    gradient = Budget(steps=settings.gradient_steps, lr=1e-3, segments_per_step=settings.gradient_segments)

    def alternate(arm: str, seed: int, cell: str, initial: CellAtoms, shape: Geometry) -> CellAtoms:
        began = time.perf_counter()
        fitted = fit_cell(cell, intervals, initial, shape, alternating, device=settings.device)
        last = fitted.record["history"][-1]
        record["fits"].append(
            {
                "arm": arm,
                "seed": seed,
                "atoms": shape.n_atoms,
                "pool_len": shape.pool_len,
                "segments": int(intervals.shape[0]),
                "passes": int(fitted.record["passes"]),
                "converged": bool(fitted.record["converged"]),
                "seconds": time.perf_counter() - began,
                "residual_share": float(last["residual_share"]),
                "assigned_share": float(last["assigned_share"]),
                "empty_atoms": int(last["empty_atoms"]),
            }
        )
        if fitted.atoms.structure == "S1":
            assert fitted.atoms.waveform is not None
            return CellAtoms("S1", waveform=fitted.atoms.waveform.detach().cpu())
        assert fitted.atoms.template is not None
        return CellAtoms("SF", template=fitted.atoms.template.detach().cpu())

    for seed in settings.seeds:
        # Method [1]: the start and the cell of the slice.
        start, _ = _valid_start(intervals, single, _seed("start", fold, seed), settings.start_attempts)
        frozen = start_atoms("S1", start, single)
        learned = alternate("S1-L2", seed, "S1-L2", frozen, single)
        for arm, atoms in (("S1-frozen-data", frozen), ("S1-L2", learned)):
            tokens = both(lambda rows, atoms=atoms: cell_tokens(rows, atoms, "cosine", pool_len, settings.device))
            yield arm, seed, counts(arm, tokens, n_atoms)

        # Methods [2] and [4]: one draw of K * D windows for both.
        start, attempts = _valid_start(
            intervals, multi, _seed("start", fold, seed, "multichannel"), settings.start_attempts
        )
        record["start_attempts"].append(attempts)
        templates = start_atoms("SF", start, multi)
        learned = alternate("SF-L1", seed, "SF-L1", templates, multi)
        for arm, atoms in (("SF-start", templates), ("SF-L1", learned)):
            tokens = both(lambda rows, atoms=atoms: cell_tokens(rows, atoms, "cosine", pool_len, settings.device))
            yield arm, seed, counts(arm, tokens, n_atoms)

        factors = start_atoms("SR", start, multi)
        idle = frozen_cell("SR-L5", factors, multi, settings.device)
        tokens = both(lambda rows, model=idle: model_tokens(rows, model, settings.device))
        yield "SR-start", seed, counts("SR-start", tokens, n_atoms)
        began = time.perf_counter()
        order = _seed("order", fold, seed) % 2**31
        with _deterministic():
            trained = fit_cell("SR-L5", intervals, factors, multi, gradient, seed=order, device=settings.device)
        assert trained.model is not None
        history = trained.model.history
        residuals = [float(row["residual_frac"]) for row in history]
        record["gradient_fits"].append(
            {
                "arm": "SR-L5",
                "seed": seed,
                "steps": int(trained.record["steps"]),
                "epochs": int(trained.record["epochs"]),
                "seconds": time.perf_counter() - began,
                **residual_shares(residuals),
                "residuals": residuals,
                "effective_atoms": float(history[-1]["n_effective_atoms"]),
                "atoms_never_won": float(history[-1]["n_atoms_never_won"]),
            }
        )
        tokens = both(lambda rows, model=trained: model_tokens(rows, model, settings.device))
        yield "SR-L5", seed, counts("SR-L5", tokens, n_atoms)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def final_fold(
    study: Any, prepared: Any, control_spectral: dict[str, Any], settings: Any, fold: int
) -> tuple[list[Any], pl.DataFrame, dict[str, Any]]:
    """Both targets of one fold: the blocks of the six-class task, the pairs of the recording test, and a record."""
    from eeg_compare.slice.detect import detection_frame
    from eeg_compare.slice.heads import example_weights, logistic_probabilities, prior_probabilities, standardize
    from eeg_compare.slice.runner import LOGISTIC_PASSES, NULL_ARM, FoldHeads, _seed

    record: dict[str, Any] = {"fold": fold, "fits": [], "gradient_fits": [], "counts": [], "start_attempts": []}
    helper = FoldHeads(study, settings, fold)
    train, validation, targets = helper.train, helper.validation, helper.targets
    helper.add("prior", 0, "prior", 0, "full", prior_probabilities(targets[train], validation.size, helper.n_classes))
    x_train, x_test = standardize(prepared.spectral["full"][train], prepared.spectral["full"][validation])
    for number in range(settings.null_permutations):
        permuted = np.random.default_rng(_seed("null", number, fold)).permutation(targets[train])
        weights = example_weights(permuted, helper.patients[train], helper.n_classes)
        found, _ = logistic_probabilities(
            x_train, permuted, weights, x_test, helper.n_classes, max_iter=LOGISTIC_PASSES
        )
        helper.add(NULL_ARM, number, "logistic", 0, "full", found)
    sets = []
    for arm, seed, features in _sets(study, prepared, control_spectral, settings, fold, record):
        sets.append((arm, seed, features))
        helper.heads(
            arm,
            seed,
            {
                "full": features["full"][0],
                "event": features["event"][0],
                "context": features["context"][0],
                "displaced": features["full"][1],
            },
        )
    pairs = detection_frame(study, prepared, control_spectral, settings, fold, sets)
    record["logistic_passes"] = helper.logistic_passes
    record["seconds"] = dict(helper.seconds)
    return helper.blocks, pairs, record


def run_final(
    study: Any,
    manifest: Any,
    scales: Any,
    settings: Any,
    output: Path,
    inputs: dict[str, Any],
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the last step, fold by fold, into a directory that a later call continues.

    The directory gets ``config.json``, then two tables and one record per fold
    under ``folds/``, then a second computation of fold 0, and at the end
    ``predictions.parquet`` (the six-class task), ``pairs.parquet`` (the
    recording test), ``examples.parquet`` and ``report.json``.

    Raises
    ------
    ValueError
        If the directory holds a complete run, or a run with other settings or inputs.
    """
    import torch

    from eeg_compare.data.provenance import write_json
    from eeg_compare.device import resolve_device
    from eeg_compare.slice.detect import compare_pairs
    from eeg_compare.slice.features import band_features
    from eeg_compare.slice.levels import compare_frames
    from eeg_compare.slice.runner import build_report, predictions_frame, prepare
    from eeg_compare.slice.signals import study_clip
    from eeg_compare.slice.study import clip_shares

    config = orjson.loads(
        orjson.dumps(
            {"schema_version": SCHEMA_VERSION, "step": "final", "settings": asdict(settings), "inputs": inputs}
        )
    )
    parts = output / "folds"
    if output.exists():
        if (output / "report.json").exists():
            raise ValueError(f"{output} holds a complete run; a run is never overwritten")
        stored = output / "config.json"
        if not stored.exists() or orjson.loads(stored.read_bytes()) != config:
            raise ValueError(f"{output} holds a run with other settings or inputs")
    else:
        parts.mkdir(parents=True)
        write_json(output / "config.json", config)
    device = resolve_device(settings.device)

    def ready() -> tuple[Any, dict[str, Any]]:
        prepared = prepare(study, settings)
        frame = int(round(study.sfreq))
        control = {
            name: band_features(
                study.controls, prepared.readouts[name].ranges, study.sfreq, nperseg=frame, device=settings.device
            )
            for name in PAIR_READOUTS
        }
        return prepared, control

    prepared, control = ready()
    names = [(f"fold-{fold}", fold) for fold in range(study.n_folds)] + [("repeat-0", 0)]
    for name, fold in names:
        if (parts / f"{name}.json").exists():
            continue
        began = time.perf_counter()
        blocks, pairs, record = final_fold(
            study, *(ready() if name.startswith("repeat") else (prepared, control)), settings, fold
        )
        record["total_seconds"] = time.perf_counter() - began
        record["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        for suffix in (".parquet", "-pairs.parquet"):
            (parts / f"{name}{suffix}").unlink(missing_ok=True)
        predictions_frame(study, blocks).write_parquet(parts / f"{name}.parquet")
        pairs.write_parquet(parts / f"{name}-pairs.parquet")
        write_json(parts / f"{name}.json", record)
        if progress is not None:
            progress(
                f"{name}: {len(blocks)} blocks and {pairs.height} pair scores in {record['total_seconds'] / 60:.1f} min"
            )
    records = {name: orjson.loads((parts / f"{name}.json").read_bytes()) for name, _ in names}
    folds = [records[f"fold-{fold}"] for fold in range(study.n_folds)]
    determinism = compare_frames(pl.read_parquet(parts / "fold-0.parquet"), pl.read_parquet(parts / "repeat-0.parquet"))
    clip = clip_shares(study, manifest, scales, study_clip(manifest.config.preprocessing))
    report = build_report(study, settings, inputs, prepared, folds, determinism, clip, 4)
    report["step"] = "final"
    report["gate_determinism"] = compare_pairs(
        pl.read_parquet(parts / "fold-0-pairs.parquet"), pl.read_parquet(parts / "repeat-0-pairs.parquet")
    )
    report["fits"] = [record["fits"] for record in folds]
    report["gradient_fits"] = [record["gradient_fits"] for record in folds]
    report["seconds"] = {name: record["seconds"] for name, record in records.items()}
    report["total_seconds"] = sum(record["total_seconds"] for record in records.values())
    report["peak_gpu_bytes"] = max(record["peak_gpu_bytes"] for record in records.values())
    pl.concat([pl.read_parquet(parts / f"fold-{fold}.parquet") for fold in range(study.n_folds)]).write_parquet(
        output / "predictions.parquet"
    )
    pl.concat([pl.read_parquet(parts / f"fold-{fold}-pairs.parquet") for fold in range(study.n_folds)]).write_parquet(
        output / "pairs.parquet"
    )
    study.events.select("example_id", "cluster_id", "label", "target", "row_weight", "fold").write_parquet(
        output / "examples.parquet"
    )
    write_json(output / "report.json", report)
    return report


def measure_final(root: Path, data: RunData, margin: float, n_draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """The numbers of the last step from a stored run.

    Returns
    -------
    dict
        ``scores`` (the six-class score of every arm on both heads), ``six_class``
        (paired differences: a method against the spectral control, against its
        start, and against another method), ``recording`` (the recording test:
        its rows and the same differences by class), and ``budget`` (the share
        of the residual decrease at three quarters of the passes of every gradient fit).
    """
    scores = _Scores(data, n_draws, seed)
    learned = [pair[0] for pair in METHODS.values()]
    contrasts = [(arm, "spectral") for arm in learned] + list(METHODS.values())
    contrasts += [(learned[2], learned[1]), (learned[2], learned[0]), (learned[1], learned[0])]
    six = [scores.pair(a, b, head) for a, b in contrasts for head in HEADS]
    recording = read_detection(root, n_draws, seed, contrasts)
    fits = [row for fold in data.report.get("gradient_fits", []) for row in fold]
    return {
        "margin": margin,
        "scores": {arm: {head: scores.score(arm, head)[0] for head in HEADS} for arm in FINAL_ARMS},
        "displaced": {arm: {head: scores.score(arm, head, "displaced")[0] for head in HEADS} for arm in FINAL_ARMS},
        "six_class": six,
        "recording": recording,
        "budget": [row["share"] for row in fits],
        "gradient_fits": fits,
    }


def evaluate_final(numbers: dict[str, Any]) -> dict[str, Any]:
    """Apply the rules of the last step to its numbers; no data is read.

    A method beats band power on the six-class task if its score is above that
    of ``spectral`` by more than the margin on both heads. It beats band power
    on the recording test of a class if its value on the ``full`` readout is
    above that of ``spectral`` with a paired interval above zero on both heads.
    "Learning adds" has the same form against the start of the method.

    Returns
    -------
    dict
        For every method its ``beats_band_power`` and ``learning_adds`` by
        target, and its ``outcome``: ``beats_band_power``, ``learning_adds`` or
        ``no_advantage``. ``overall`` is ``advantage`` if a method beats band
        power, else ``no_advantage``. ``budget_enough`` says whether every
        gradient fit had the share ``BUDGET_SHARE`` of its residual decrease at
        three quarters of its passes.
    """
    margin = float(numbers["margin"])

    def six(first: str, second: str) -> bool:
        rows = [row for row in numbers["six_class"] if (row["first"], row["second"]) == (first, second)]
        return len(rows) == len(HEADS) and all(row["difference"] > margin for row in rows)

    def recording(first: str, second: str, label: str) -> bool:
        wanted = {(f"{first}/{head}/full", f"{second}/{head}/full") for head in HEADS}
        rows = [
            row
            for row in numbers["recording"]["differences"]
            if row["class"] == label and (row["first"], row["second"]) in wanted
        ]
        return len(rows) == len(HEADS) and all(row["difference"] > 0 and row["low"] > 0 for row in rows)

    methods = {}
    for name, (learned, start) in METHODS.items():
        beats = {"six_class": six(learned, "spectral"), **{c: recording(learned, "spectral", c) for c in CLASSES}}
        adds = {"six_class": six(learned, start), **{c: recording(learned, start, c) for c in CLASSES}}
        outcome = (
            "beats_band_power" if any(beats.values()) else "learning_adds" if any(adds.values()) else "no_advantage"
        )
        methods[name] = {
            "cell": learned,
            "start": start,
            "beats_band_power": beats,
            "learning_adds": adds,
            "outcome": outcome,
        }
    shares = [share for share in numbers["budget"] if share is not None and share == share]
    return {
        "methods": methods,
        "overall": "advantage" if any(m["outcome"] == "beats_band_power" for m in methods.values()) else "no_advantage",
        "budget_enough": bool(shares) and len(shares) == len(numbers["budget"]) and min(shares) >= BUDGET_SHARE,
    }


def render_final(numbers: dict[str, Any], outcomes: dict[str, Any]) -> str:
    """The last step as text: the six-class scores, the recording test for the two classes, and the rules."""
    lines = [
        "Last step: the three methods on both targets",
        "",
        "Six-class score (full readout) and its control context",
    ]
    lines += _table(
        ["arm", "logistic", "forest", "displaced, logistic", "displaced, forest"],
        [
            [
                arm,
                *(f"{numbers['scores'][arm][head]:.3f}" for head in HEADS),
                *(f"{numbers['displaced'][arm][head]:.3f}" for head in HEADS),
            ]
            for arm in FINAL_ARMS
        ],
    )
    lines += [
        "",
        f"Six-class differences (first minus second; margin {numbers['margin']:.3f})",
        *_pairs(numbers["six_class"]),
    ]
    rows = {(r["arm"], r["head"], r["readout"], r["class"]): r for r in numbers["recording"]["rows"]}
    for readout in ("full", "event"):
        lines += ["", f"Recording test, readout {readout}: value (low to high); chance 0.5"]
        table = []
        for arm in FINAL_ARMS:
            for head in HEADS:
                cells = [rows.get((arm, head, readout, label)) for label in (*CLASSES, "pled", "eyem", "bckg")]
                table.append(
                    [arm, head, *(f"{c['value']:.2f} ({c['low']:.2f} to {c['high']:.2f})" if c else "" for c in cells)]
                )
        lines += _table(["arm", "head", *CLASSES, "pled", "eyem", "bckg"], table)
    lines += ["", "Recording test, differences for spsw and gped (first minus second; arm/head/readout)"]
    lines += _table(
        ["first", "second", "class", "difference", "interval"],
        [
            [r["first"], r["second"], r["class"], f"{r['difference']:+.3f}", f"{r['low']:+.3f} to {r['high']:+.3f}"]
            for r in numbers["recording"]["differences"]
            if r["class"] in CLASSES
        ],
    )
    null = ", ".join(f"{row['class']} {row['value']:.3f}" for row in numbers["recording"]["null"])
    gate = numbers["recording"]["gate_determinism"]
    lines += [
        "",
        f"Recording test gates: null {null}; determinism largest difference {gate['largest']:.2e}"
        + "".join(f", {head} {value:.2e}" for head, value in gate.get("by_head", {}).items())
        + "".join(f"; {arm} differs by {value:.2e}" for arm, value in gate.get("by_arm", {}).items() if value > 0),
        "",
        "Gradient fits (SR-L5): residual by pass, and the share of its decrease at three quarters of the passes",
    ]
    lines += _table(
        ["seed", "steps", "passes", "seconds", "first", "three quarters", "last", "share", "effective atoms"],
        [
            [
                str(row["seed"]),
                str(row["steps"]),
                str(row["epochs"]),
                f"{row['seconds']:.0f}",
                f"{row['residual_first']:.3f}",
                f"{row['residual_three_quarters']:.3f}",
                f"{row['residual_last']:.3f}",
                "none" if row["share"] is None else f"{row['share']:.3f}",
                f"{row['effective_atoms']:.1f}",
            ]
            for row in numbers["gradient_fits"]
        ],
    )
    lines += ["", "Rules"]
    for name, method in outcomes["methods"].items():
        beats = ", ".join(target for target, value in method["beats_band_power"].items() if value) or "nowhere"
        adds = ", ".join(target for target, value in method["learning_adds"].items() if value) or "nowhere"
        lines.append(
            f"  {name} {method['cell']:<6} beats band power: {beats}; learning adds to {method['start']}: {adds}; "
            f"outcome {method['outcome']}"
        )
    lines.append(f"Budget of the gradient fits: {'enough' if outcomes['budget_enough'] else 'not shown to be enough'}")
    lines.append(f"Overall: {outcomes['overall']}")
    return "\n".join(lines) + "\n"
