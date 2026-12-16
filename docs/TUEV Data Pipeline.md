# TUEV Data Pipeline

Implemented 2026-11-23. Revised the same day for the changes that the plan review required: session clusters, stratified folds, row weights, a conflict report, displaced control contexts and the common signal contract ([Comparison Plan](Comparison%20Plan.md)). The test suite passed on the HPC on 2026-11-24, and the manifest and signal audits ran on the corpus (see "Validation Status and Acceptance"). All commands in this note are for the HPC. The implementation supplies stage 1 of the comparison plan, which the user accepted as complete on 2026-11-24 with one recorded exception (the artifact check of the signal audit).

## Inputs and Identity

The corpus root contains separate official training and evaluation directories. Every EDF needs one same-stem `.rec` companion. Directory names are configurable with `--train-subdir` and `--eval-subdir`; paths in artifacts remain relative to the corpus root, so the dataset can move between mounts.

An explicit identity CSV is required:

```csv
edf_path,patient_id,session_id,identity_source
train/00000001/00000001_00000001.edf,00000001,,patient folder of the corpus README
eval/032/bckg_032_a_.edf,,032,session index of the corpus README
```

These rows are fictional. Paths are relative to the corpus root that `--root` names (`$DATA_DIR/v2.0.1/edf`). The corpus README describes a training path as `train/<patient>/<patient>_<file>.edf` and an evaluation path as `eval/<session index>/<file>.edf`; check the folders on disk against it, because the earlier inventory found patient folders with letter codes. Keep the real mapping under ignored `data/` or outside the repository. `identity_source` records the evidence; the software cannot independently prove that the supplied IDs identify people. A row needs its evidence and at least one of the two IDs. Duplicated mapping rows, missing mappings and unused mappings are errors. The reader never guesses an identity from a path.

Each recording belongs to one cluster, the independent unit for folds, partitions and resampling:

- A training recording clusters by patient and needs a `patient_id`. Its cluster ID is `patient:<patient_id>`.
- An evaluation recording uses the kind that `[splits] eval_cluster` declares. With `"patient"` (the dataclass default) it needs a `patient_id`. With `"session"` (the value in `configs/tuev.toml`) it needs a `session_id`, and its cluster ID is `session:<session_id>`. TUEV v2.0.1 gives a random session index for each evaluation file and no patient identity.

`scripts/make_tuev_identities.py` writes this CSV from the folder layout of the corpus. The folder that holds a training file names its patient, and the folder that holds an evaluation file names its session index; the earlier inventory of this corpus used the same rule. The script is a separate, explicit step: the manifest build itself never reads an identity from a path. It needs only the standard library, refuses to overwrite its output, and prints a summary to review before the build: the files and groups of each official split, the files without one `.rec` companion, the files whose name does not contain the name of their folder, and whether the counts match v2.0.1 (359 files of 290 patients, 159 files of 80 sessions).

```bash
python scripts/make_tuev_identities.py --root "$DATA_DIR/v2.0.1/edf" --output data/tuev_identities.csv
```

Patient IDs that are present use one namespace across the official splits, and a patient in both splits is an error. With session clusters this check cannot cover the evaluation set: its disjointness from the training patients then rests on the corpus documentation, and two sessions can belong to one person. The manifest records this in `cluster_policy`. Do not report evaluation sessions as verified independent patients.

### Identical EDF files

TUEV v2.0.1 holds EDF files with identical bytes. A scan of the corpus in November 2026 found 20 groups, all in the training set. Each group is one file in two patient folders with adjacent codes, and the two annotation files of each group differ. The 20 groups join 16 pairs of folders, so the 290 training folders hold at most 274 independent patients. No group joins the training and the evaluation set. The evaluation files are pruned segments, so identical bytes cannot show if an evaluation session comes from a training patient.

A recording belongs to one person. Two folders with the same recording therefore name the same person, or one of them is wrong. `[splits] duplicate_content` sets the rule:

- `"error"` (the dataclass default) stops the build before the output directory exists and names the files of each group.
- `"merge"` (the value in the configuration files) keeps one recording per group, the one with the first path. Its annotation rows are the rows of all copies. Rows that both files hold raise `row_weight` and count as duplicate rows, so the row-weighted score still counts each row as the published row-level protocol does. A mark in one file that overlaps a mark of another class in the other file meets the usual conflict rule. The clusters of a group become one cluster, and the join is transitive. The merged cluster ID lists the folder IDs with `+` between them, for example `patient:patient_001+patient_002`, and every recording of the joined folders carries it.

A group that joins the training and the evaluation set always stops the build, because it is a leak between the official sets and needs its own decision. `metadata.json` holds `duplicate_content`: the policy and, per group, the files, the joined clusters, the rows and classes of each annotation file, the intervals that both files mark, and the conflicts. Each example records the file of each of its rows in `annotation_sources`, parallel to `annotation_lines`.

## Signal Contract

[configs/tuev.toml](../configs/tuev.toml) holds the common comparison protocol. The dataclass defaults in `config.py` differ from it (0.1 Hz high-pass, 60 Hz notch, no normalization), so always pass a configuration file.

| Component | `configs/tuev.toml` | Alternatives |
|---|---|---|
| Input | Referential electrodes with one reference suffix | Already bipolar EDF channels |
| Output montage | All 22 canonical TUEV derivations, in annotation order | Any explicit unique subset/order of those names |
| Native-rate filtering | Band-pass 1 to 30 Hz, no notch (the low-pass removes the 60 Hz line) | `configs/tuev_wide.toml`: 1 to 70 Hz with a 60 Hz notch; 0 disables a passband edge, `[]` disables the notch |
| Resampling | 250 Hz, rational polyphase ratio | Explicit target frequency |
| Normalization | Lower-median/MAD scaling per channel | Per-channel z-score, or none (physical values in volts) |
| Normalization scope | Complete recording | Real samples of an example |
| Clipping | 50 robust units | Another threshold in the resulting units, or none (`configs/tuev_noclip.toml`, for the amplitude audit only) |
| Missing channels | Error | Exclude the complete recording with a recorded reason |

These are study choices, not verified reproduction settings. Scaling per recording removes electrode gain and keeps the amplitude relations inside a recording. Scaling each 5 s example would divide every channel by the amplitude of an event that fills the example. The clip value comes from the signal audit without a clip: in robust units, eye movements reach 56 and artifacts 2,426, so a clip of 50 leaves the physiological classes whole and bounds the artifacts. The retained model clips its own rows at 20, and its training log counts the samples at or above 20; with the loader clip of 50 and the comparison adapters, that log column is the share of samples at or above 20 units and not the share at the clip. Inspect the corpus's physical units and channel labels on the HPC before treating the result as validated. No implicit CAR, interpolation, bad-channel sidecar lookup, or old experiment preprocessing is applied. A manifest holds one band; the wide band needs its own manifest and cache entries.

Channel matching accepts an optional `EEG ` prefix and `-REF`/`-LE` suffix. T7/T8/P7/P8 map to the legacy T3/T4/T5/T6 names. Duplicated canonical inputs and mixed reference suffixes are rejected. Already bipolar inputs can use a reversed pair; its coefficient is recorded as -1. `recordings.parquet` stores the ordered EDF names and the exact channel matrix.

MNE includes only the required channels. Waveform loading uses `preload=True`, which avoids per-slice mixed-rate resampling artifacts described in the [MNE EDF reader documentation](https://mne.tools/stable/generated/mne.io.read_raw_edf.html). The selected-channel native clock is recorded in the manifest. Filtering uses complete recordings, followed by resampling from recording time zero, then normalization of the recording, then example extraction. FIR settings are explicit: zero phase, Hamming window, `firwin`, and `reflect_limited` boundary padding, following the [MNE filter API](https://mne.tools/stable/generated/mne.filter.filter_data.html). Reflection effects at actual recording boundaries still need inspection.

Z-scores use population standard deviation. MAD scaling uses the lower median, factor 1.4826, a 1% standard-deviation floor, and an absolute floor of 1e-12 volts. These are loader transformations. The retained encoder has its own per-segment scaling; with this configuration use the comparison adapters (`eeg_compare.adapters.models`), whose `input_scaling="external"` turns that scaling off, so the signal is not normalized twice.

## Examples and Exclusions

Defaults define a five-second context from two seconds before annotation onset to three seconds after it. The output has 1250 samples at 250 Hz. Start positions round to the nearest target sample, with exact ties toward positive infinity. Original annotation times and the fractional onset offset are retained. There is no crop-to-pooling-length step and no shifting of an edge example into the record.

- `unit="interval"` merges channels with identical onset, offset and class into one multichannel example. `unit="annotation"` retains separate channel marks. Exact duplicate rows merge in both modes, retaining every source line number.
- `row_weight` is the number of source annotation rows of an example, duplicates included. The published TUEV protocol uses one example per row, so a score weighted by `row_weight` is the one that compares with the literature. The unweighted score on merged intervals is the primary one.
- Conflicts mean overlapping half-open annotated intervals with different labels on any channel. Each example records the other classes that it meets in `conflict_class_codes`, whatever the rule. Other labels inside the wider context are recorded separately.
- `conflict_policy` decides what a conflict excludes. `"background_yields"` (the value in the configuration files) reads a background mark as "no event on this channel": a background interval that meets another class is excluded as `background_with_other_class`, an interval of another class stays when background is all that it meets, and two other classes that meet exclude each other as `conflicting_annotation`. `"drop"` (the dataclass default) excludes every conflicting interval. `"keep"` excludes none; a manifest with this rule holds the examples of the published row-level protocol.
- `metadata.json` holds a `conflict_report`: per official split and class, the intervals and rows in all, those with a conflict, and those kept under each of the three rules. One build gives all rules; `build` also logs the classes with conflicts. In TUEV v2.0.1 one interval in five has a conflict, mostly an artifact on some channels with another class on other channels (see the audit in the comparison plan).
- Contexts crossing recording boundaries are excluded by default. `edge_policy="zero_pad"` pads after normalizing real samples and returns a sample mask. Padding never contributes to example normalization statistics.
- Marks wholly on excluded output channels are excluded by name; canonical `.rec` channel indices are never renumbered. Missing-channel recording exclusions also appear on every affected example.
- Overlapping contexts receive a connected-component group ID, including excluded contexts, within each example kind. All remain on their recording's cluster partition.
- Unannotated time creates no examples or background labels. Source class codes 1–6 map to targets 0–5 in the order spsw, gped, pled, eyem, artf, bckg.

With `displaced_controls = true`, each kept event example also gets one displaced control (`kind="displaced"`): a context of the same recording whose every sample is at least `displaced_gap_seconds` (10 s) from every annotation row on any channel. A hash of the event ID draws its start uniformly from the free starts of the recording, so the draw is reproducible and needs no seed. The control records its event in `source_example_id` and carries that event's class and `row_weight`. It serves the record-only control of the plan: it asks whether the recording alone predicts the class. It is never an event example, and unannotated time stays unlabeled for every other purpose. A recording without a free start yields no control (`recordings_without_displaced_context` in the statistics). The displaced settings do not change the IDs of event examples.

Malformed annotations, nonfinite/negative times, fractional class/channel codes, unknown codes, nonpositive intervals, and annotations extending beyond a record are errors. The strict `parse_annotations` API is used here; the original `parse_rec` compatibility helper remains unchanged.

Record IDs bind the relative EDF path and EDF/REC content hashes. Example IDs bind that recording snapshot, annotation identity, context geometry (the seconds before and after onset, and the unit) and target rate. The edge rule and the conflict rule decide which examples are kept and do not enter the ID, so one example has one ID in two manifests that differ only in those rules, and predictions pair across them. They are independent of the input sequence order within that snapshot. The manifest hash is still required when comparing outputs across preprocessing arms.

## Manifests and Folds

`build` writes one Parquet example shard per recording, plus `recordings.parquet`, `splits.parquet`, and a final `metadata.json` completion marker. Excluded examples remain in the shards with their reasons. No signal arrays enter these manifests. Content hashing reads the complete EDF files, so the build is still an I/O pass over the corpus even though it does not decode waveform samples. The manifest schema version is 2; a version-1 manifest is refused.

`[splits] stratify` selects the fold rule for the training patients:

- `"class_presence"` (the value in `configs/tuev.toml`): iterative stratification by the classes of each patient's kept event examples. The class with the fewest unassigned patients goes first. Each of its patients goes to the fold that still wants most patients of that class, then to the fold that wants most patients in all, then by a seeded hash. The number of patients per class is then as even over the folds as the counts allow. Fold sizes are close to equal but not guaranteed within one; `fold_sizes` reports them. The rule uses training labels only.
- `"none"` (the dataclass default): patients are hash-shuffled with the declared seed and dealt across the folds. Patient counts differ by at most one, and labels are not used.

The stratified rule reads the classes of the kept examples, so a manifest that is built with another edge or conflict rule can have other folds. Compare such rules inside one manifest, not across two.

Fold `f` uses the patients assigned to `f` for validation and the remaining training patients for fitting. Official evaluation clusters always have fold -1 and stay in evaluation. Duplicate EDF bytes and a known patient in both official splits fail explicitly. `load_manifest` recomputes the assignments from the recordings and, for the stratified rule, from the class presence in the example shards, and refuses a manifest whose stored assignments differ.

The manifest reports, for every fold and partition, the examples per class, the clusters that hold each class, and the missing classes. The cluster counts are the effective sample size of a patient-level resampling. Missing classes do not trigger silent reshuffling. Call `manifest.require_class_coverage(f)` before a six-class development benchmark, and report any later split-policy change.

The manifest stores resolved configuration, identity-map hash, cluster policy, source hashes, artifact hashes, data-pipeline source hashes and numerical-library versions. The loader verifies artifacts and fold assignments. The reader then compares the code and the libraries of the build with the current ones, in two scopes. The tables scope holds every data and preprocessing module except the reader (`dataset.py`) and the command line (`cli.py`), and every recorded library; a difference there means that the manifest must be rebuilt. The signal scope holds what makes a preprocessed recording: `config.py`, `recordings.py`, the preprocessing package, and MNE, NumPy and SciPy. The recording cache is keyed by this scope and the preprocessing configuration, so a cached recording stays valid after a manifest rebuild that leaves the signal scope unchanged. An edit of the reader, the command line, an adapter or a script invalidates neither a manifest nor the cache. Existing output directories are refused; an interrupted build without a valid completion marker is unusable.

## HPC Workflow

For the existing EEG container, complete [HPC Container Setup](HPC%20Container.md) and its environment report first. That guide preserves the image's Torch installation and records the image identity and installed package snapshot. For an isolated environment, resolve and commit its lockfile on the cluster. In either case, run the tests before creating manifests.

The commands use `python`, the interpreter of the active environment. If `eeg_compare` is not installed in that interpreter, prefix a command with `PYTHONPATH=src`. The corpus is TUEV v2.0.1 at `$DATA_DIR/v2.0.1`, with the official directories `edf/train` and `edf/eval` below it. `DATA_DIR` comes from the `.env` file of the HPC project; if the shell does not hold it, load it with `set -a; source .env; set +a`.

```bash
set -e
python -m pytest -q

python -m eeg_compare.data.cli build \
  --root "$DATA_DIR/v2.0.1/edf" --version v2.0.1 \
  --identities data/tuev_identities.csv --config configs/tuev.toml \
  --output artifacts/tuev-manifest-001

python -m eeg_compare.data.cli check \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-001 \
  --split train --fold 0 --limit 8 --cache-dir cache/tuev \
  --output artifacts/tuev-signal-check-001.json
```

`check` deterministically samples the selected partition and records shapes, validity counts and timing offsets. `--kind displaced` checks the control contexts. It is a smoke check, not a completed corpus audit. Evaluation loading requires explicit `--allow-eval` or `allow_eval=True`. Keep evaluation examples out of method development.

After `build`, read these parts of `metadata.json` before any fit: `statistics` (kept examples and rows, exclusions, displaced controls), `duplicate_content`, `conflict_report`, `fold_sizes`, `class_coverage` and `cluster_policy`. Reconcile the row counts with the corpus inventory of the plan (83,932 training and 29,421 evaluation rows in v2.0.1).

The programmatic dataset interface is:

```python
import os
from pathlib import Path
from torch.utils.data import DataLoader
from eeg_compare.adapters.models import ComparisonSeparableSAE, ComparisonSeparableSpec, SignalPairs
from eeg_compare.data.dataset import Partition, ReaderOptions, TUEVDataset

root = Path(os.environ["DATA_DIR"]) / "v2.0.1" / "edf"
dataset = TUEVDataset(
    root,
    Path("artifacts/tuev-manifest-001"),
    Partition("train", validation_fold=0),
    ReaderOptions(cache_dir=Path("cache/tuev")),
)
dataset.manifest.require_class_coverage(0)
loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)

controls = TUEVDataset(
    root,
    Path("artifacts/tuev-manifest-001"),
    Partition("train", validation_fold=0, kind="displaced"),
)

model = ComparisonSeparableSAE(ComparisonSeparableSpec(n_atoms=32, atom_len=250, pool_len=250, n_projections=4))
pairs = DataLoader(SignalPairs(dataset), batch_size=16)
```

Each batch contains `signal` (B,C,T), `target` (B,), `example_id`, `row_weight` (B,), `valid_samples` (B,T), and `valid_channels` (B,C). Flat channels are flagged, not silently repaired. `dataset.example_metadata(i)` exposes annotation lines, channels, intervals, the example kind, the source example of a control, and overlap groups. A dataset holds one example kind. `Partition(conflict_view="keep")` also selects the events that only the conflict rule excludes. This view holds the examples of the published row-level protocol with the folds and IDs of the same manifest, so use it, and not a second manifest, for a comparison with published numbers. The edge, channel and recording rules still apply to it, and it has no displaced controls. `check --conflict-view keep` reads examples of this view. `SignalPairs` gives the `(signal, target)` items that the retained trainer expects; that trainer rebuilds its own loader with uniform shuffling, so patient-balanced exposure still needs the common training adapter.

Processed recordings use a bounded per-worker LRU cache (one recording by default). Optional disk caching uses source/preprocessing/runtime keys, checksums, atomic completion markers and POSIX locks. Use storage with working POSIX advisory locks for multiple workers, such as cluster scratch. Cache data are read-only and cannot be modified by example normalization. Peak preprocessing memory still scales with the largest recording; block processing of very long EDFs is future work. Source hashes are checked on first access per worker and again when file metadata changes.

## Signal Audit

`scripts/audit_manifest.py` checks a manifest from its tables: the counts, the conflicts, the context starts, the distance of the controls, and the channel matrices against the electrode names. It reads no signal.

`scripts/audit_signals.py` reads signals. It uses the training patients only (the validation partition of every fold) and leaves the evaluation set closed. For each class it reports the scale and the clipped share of the values, the share of the power in the bands around the configured passband, and two measures of each event against its signal:

- the marked-channel AUROC: the probability that a marked channel has more energy than another channel, in each of the five seconds of the context and in the displaced control of the same event;
- the energy of the marked second over the other seconds, for all channels.

If the annotation times and the channel order agree with the signal, the marked-channel AUROC of a channel-local class is high in the marked second (the third) and near 0.5 in the control. The script fixes its thresholds before any run: at most 0.01 of the power above the low-pass edge plus 10 Hz; a per-channel standard deviation of background contexts between 0.2 and 5 units; and, for eye movement and artifact, an AUROC of at least 0.60 in the marked second with a gain of at least 0.05 over the control. It returns 0 when all checks pass, 1 when one fails, and 2 on an error. The periodic classes and `spsw` are reported without a threshold.

```bash
PYTHONPATH="$PWD/src" python scripts/audit_signals.py \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-003 \
  --cache-dir cache/tuev --output artifacts/tuev-signal-audit-003.json
```

The default reads 300 events per class and their controls; `--limit-per-class 0` reads all. The recording cache of the whole training set needs about 8 GB.

## Scale Audit

`scripts/audit_scales.py` answers one question of the signal contract before stage 3: is one robust scale per channel and recording the right shared input, or must the input be one recording scale times a channel profile that is the same for all recordings? It reads the training recordings only, filters them again without the normalization, and fits no model.

Three measures:

- **Profile.** The log scale of a channel in a recording is split into a recording part, a channel part (the fixed profile) and a rest. The rest is what a scale per channel removes and a fixed profile keeps.
- **Events in the scale.** For a channel with marks of a class, the scale from all samples is divided by the scale from the samples at least 10 s from every mark. The channels of the same recordings without a mark are the control. The mean rest on the marked channels is a second view of the same question.
- **Loud channels.** The share of channels at more than 3 times, or less than a third of, the profile. Without a scale per channel, such a channel needs a step of its own.

The rules are fixed in the script before any run (2026-11-26):

| Result | Outcome |
|---|---|
| The standard deviation of the rest is at most 0.10 | `per_channel`: the two inputs are the same in practice; the contract stays |
| The rest is larger, and the median ratio of measure 2 is at most 1.5 for every class with at least 20 marked channels | `per_channel_with_profile_level`: the contract stays primary; the fixed profile is a declared second level for the full and the rank-1 cells |
| The rest is larger, and the ratio is above 1.5 for a class | `profile_primary`: the fixed profile becomes primary, with a cap on loud channels |

Limits: measure 2 uses the class marks of the training patients for a decision of the design. The marks of TUEV cover a part of the events, so the samples far from every mark can still hold events, and the ratio is then too small.

```bash
PYTHONPATH="$PWD/src" python scripts/audit_scales.py \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-scale-audit-001.json
```

The report holds the scale of every channel of every recording, so a later fit of the profile needs no second read. It holds no patient identifier.

### Result (2026-11-26, `artifacts/tuev-scale-audit-001.json`)

The audit read all 339 training recordings of 274 patients, in the primary band, at commit 6a09ac3. Its 6 tests passed on the HPC. **Outcome by the fixed rules: `per_channel_with_profile_level`.** The scale per channel and recording stays the primary input. One recording scale times the fixed channel profile is a declared second level.

| Measure | Result | Rule |
|---|---|---|
| 1. Standard deviation of the rest | 0.28 (robust 0.24) | Fails (at most 0.10) |
| 2. Median ratio of the scale from all samples to the scale far from marks | 1.000 to 1.006 for the six classes; control 0.999 to 1.000 | Passes (at most 1.5) |
| 3. Channels at more than 3 times the profile | 0.28% of the channels, in 4.4% of the recordings; the largest is 11.5 times | No rule |

- **The three parts of the log scale.** Variance: recording 0.36, channel profile 0.025, rest 0.079. So the recordings differ most (a typical factor of 1.8), the fixed profile is small (factors 0.78 to 1.35, highest for the frontal polar pairs, lowest for the parietal pairs), and the rest is three times the variance of the profile. Half of the channels of a recording differ from the profile by more than 18%, and a tenth by more than 55%.
- **The rest belongs to the patient.** For the 30 patients with two or more recordings, the rest of two recordings of one patient correlates at 0.87, and that of two patients at 0.00; 66% of its variance lies between patients. A limit: the recordings of one patient in this corpus come mostly from one session, so this does not separate the anatomy of a patient from the electrode setup of a session.
- **The rest has spatial structure**, read after the result: three components hold 29%, 16% and 10% of its variance (frontal polar against posterior; central against temporal and ear; right central against left temporal), and 8 components hold 80%. In 19% of the recordings the left and the right side differ by more than 20% on average.
- **Events do not drive the scale.** The ratio of measure 2 is 1.00 for every class. This view is weak by its construction, because the marks cover a small part of a recording. The second view is the mean rest on the marked channels: a factor of 1.06 for `spsw`, 1.01 for `gped`, 1.06 for `pled`, 1.15 for `eyem`, 1.01 for `artf` and 1.00 for `bckg`. The marks of `pled` and `spsw` lie on about half of the channels, which also raises the recording part; with that, the scale of a marked channel is about 12% above its profile. Before the audit I had estimated up to 40% for a channel with frequent discharges. The data do not support that concern.
- **Loud channels are rare and large.** 28 channels in 15 recordings are beyond a factor of 3, most often the two ear pairs (`A1-T3`, `T4-A2`). An input without a scale per channel needs a cap for them.

What the outcome means for stage 3: the two inputs differ by a patient-specific pattern of about 28% per channel, and the marked events are not the cause. Which input is better is not decided by this audit; the slice measures it on the arms that depend on the scale.

## Exploratory Analysis

`scripts/explore_tuev.py` describes the training recordings and events before any change of a model (built 2026-12-15; the check on 8 recordings ran the same day, the full run did not yet). It fits nothing and decides nothing. The evaluation set stays closed. The measures are in `src/eeg_compare/eda/measures.py` (NumPy and SciPy only).

**Two commands.** `collect` reads the signal on the HPC and writes tables and arrays to a new directory. `render` draws the figures from that directory. It needs matplotlib and no signal, so it also runs on a copied directory.

`collect` reads every training recording through the audited reader, in three versions:

| Version | Used for | Files |
|---|---|---|
| Raw (no filter, no scale) | Mean and median Welch spectrum of every channel (pieces of 2 s); quality measures of every channel | `spectra.npz`, `recordings.parquet` |
| Band of the manifest, robust units, clip | Energy of every channel in segments of 10 s; measures of every kept event and of its displaced control | `segments.npz`, `events.parquet` |
| 1 to 70 Hz with the 60 Hz notch (recordings of the gallery only) | 8 s around a fixed draw of events, beside the same samples in the band of the manifest | `gallery.npz`, `gallery.parquet` |

- **Quality measures of a channel:** scale, share of flat seconds, share of the power in 58 to 62 Hz, below 1 Hz and in 30 to 100 Hz, ratio of the mean to the median spectrum (short loud stretches), slope of the spectrum in 2 to 30 Hz, share of samples beyond 20 units and at the clip, kurtosis.
- **Measures of an event** (study input, marked second): peak on the marked channels with its time, sign and width at half height; channels at half of the peak or more; share of the energy that one spatial pattern times one waveform explains; energy on the marked channels against the energy of the 5 s context. The displaced control of the event gives the same measures on the same channels, away from every mark.
- **Gallery draw:** 48 events per class and all spike events (up to 150). The clusters of a class take turns in a fixed pseudo-random order, so one patient does not fill a gallery and the choice does not depend on how an event looks. Marks come in runs, so the draw has two passes: the first takes only events at least 8 s from every event of their class and recording that it took before, and the second fills the rest of the quota. The pages show the events in the order of the draw, so the first pages hold distinct stretches of signal.
- **Controls of the gallery:** for every gallery event, the same 8 s around its displaced control, in the band of the manifest (`control` in `gallery.npz`). The largest value of any signal, aligned at its peak, gives a mean with a peak. The controls show how much of a mean waveform comes from the alignment alone.

`render` writes:

| File | Content |
|---|---|
| `psd_traces.png`, `psd_outliers.csv` | The spectrum of every recording (absolute, and with its level removed), the 10 most unusual shapes in color, and all recordings in order of the distance of their shape from the median |
| `psd_by_content.png` | The shape of the spectrum by the epileptiform classes that a recording holds |
| `channel_measures.png`, `channel_outliers.csv` | The distribution of every quality measure, and the channels at more than 5 robust deviations (every flat channel is listed) |
| `channel_profile.png` | Relative scale and high-frequency share by channel |
| `segments_by_class.png` | Energy of the 10 s segments by the class of the marks inside, with the 99th percentile of the unmarked segments |
| `segments_loudest.png` | Channel by time images of the six recordings with the most loud segments |
| `event_measures.png` | Every event measure by class, events against displaced controls |
| `events_<class>_wide_<page>.png`, `events_<class>_model_<page>.png` | Galleries: 12 events on a page, all channels, marked channels in color; as a reader sees them (1 to 70 Hz) and as a model sees them (study input) |
| `event_alignment.png` | Epileptiform events aligned at the mark and at their peak, and the mean of each cluster |
| `summary.json` | The quantiles behind the figures |

**How to read the lists.** A recording or a channel in a list is unusual in one measure. The list points at a trace that a person must look at. It is not a removal rule. In EEG the events are outliers themselves: `segments_by_class.png` shows the share of marked segments that a rule on energy would remove. A removal rule must name a technical defect (a flat channel, a clipped channel, mains interference), use no class label, and be fixed before any score is read again.

**Limits.** The measures of an event use its marked second and its marked channels, so they describe what the annotators marked. Class and patient are confounded in this corpus (the comparison plan, section "Audit of the manifests"), so a difference between the classes in a recording-level view can be a difference between patients. The reads of this analysis choose nothing by a rule; any choice that follows from them is post hoc.

```bash
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_explore_tuev.py

# a check of the wiring on 8 recordings, some minutes
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py collect \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-exploration-smoke --limit 8
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py render \
  --input artifacts/tuev-exploration-smoke --output artifacts/tuev-exploration-smoke-figures

# all 339 training recordings (three reads of each; my estimate is 20 to 40 minutes, about 150 MB written)
PYTHONPATH="$PWD/src" nohup python scripts/explore_tuev.py collect \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-exploration-001 > exploration.log 2>&1 &
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py render \
  --input artifacts/tuev-exploration-001 --output artifacts/tuev-exploration-001-figures
```

The tables hold the number of a cluster and the hash of a recording, and no patient identifier. The cluster numbers equal those of the scale audit.

### Check on 8 recordings (2026-12-15, `artifacts/tuev-exploration-smoke`)

The 9 tests passed on the HPC at commit 6d81564. The run read 8 recordings of 8 patients (one with spikes, one with `pled`, none with `gped` or eye movements). Its tables hold 197 events and 197 controls, the counts of the manifest for these recordings. Eight recordings decide nothing about the corpus; the points below are what the full run must confirm or reject.

- **The marks name a part of the events.** In the one `pled` recording, the same discharge repeats every 1.2 to 1.4 s on about 11 left-side channels, and a mark names 3 to 5 of them. In the one spike recording, the same deflection appears on unmarked channels and at unmarked times of the same 8 s. The displaced controls of `pled`, at least 10 s from every mark, have a median peak of 5.9 units against 6.7 for the events, and the event has the higher peak in 56% of the pairs.
- **The peak is not at the start of the mark.** For `pled` the peak lies 0.47 to 0.62 s after the start (quartiles), and for the 6 spikes 0.34 to 0.57 s.
- **The events are small in the study input.** The 6 spikes peak at 2.5 to 3.7 units; their controls at 2.0 to 4.5. The marked second on the marked channels holds about 6% of the energy of its 5 s context for spikes and `pled`. An even spread of the energy over the channels and the 5 s gives 3 to 4% for the same number of marked channels.
- **Unusual recordings.** Three recordings have short stretches of very large amplitude (mean over median spectrum up to 1,784; up to 6.6% of the samples of a channel at the clip). One has a mains line 37 dB above its level, and the spike recording has a broad excess of power above 15 Hz.
- **Two defects of the first build, corrected after this check:** the gallery pages showed events in the order of time, so one run of marks filled a page; and the mean of events aligned at their peak had no control.

### Full run (2026-12-15, `artifacts/tuev-exploration-001`)

The run read all 339 training recordings of 274 patients (94.1 h) at commit 5d76875. Its tables hold 7,963 events and 7,963 displaced controls, the counts of the manifest. The pytest output for 5d76875 was not sent. The reads below describe; they decide nothing. The reads marked "post hoc" were chosen after the figures were seen (`artifacts/tuev-exploration-001-posthoc.py`, not in the repository).

**Events against their displaced controls.** Study input (1 to 30 Hz, robust units), marked second, marked channels. The last two columns are post hoc: the share of pairs in which the event has the higher value, as a mean over patients with a patient bootstrap interval (chance 0.5).

| Class | Events (patients) | Peak, event against control (median) | Peak within 0.15 s of the middle of the mark | Marked channels (median) | Peak higher than control | Energy share higher than control |
|---|---|---|---|---|---|---|
| `spsw` | 105 (24) | 5.2 against 3.3 | 75% | 4 | 0.74 (0.63 to 0.85) | 0.79 (0.68 to 0.89) |
| `gped` | 1,986 (25) | 4.2 against 3.9 | 40% | 3 | 0.64 (0.57 to 0.70) | 0.61 (0.56 to 0.67) |
| `pled` | 1,635 (23) | 4.5 against 4.1 | 62% | 2 | 0.63 (0.57 to 0.70) | 0.66 (0.61 to 0.71) |
| `eyem` | 372 (33) | 11.4 against 2.8 | 64% | 2 | 0.89 (0.83 to 0.95) | 0.92 (0.87 to 0.96) |
| `artf` | 1,171 (117) | 4.2 against 3.5 | 31% | 3 | 0.72 (0.67 to 0.76) | 0.59 (0.54 to 0.65) |
| `bckg` | 2,694 (180) | 3.7 against 3.9 | 28% | 22 | 0.44 (0.41 to 0.47) | 0.46 (0.44 to 0.49) |

A peak at a random time gives 30% in the fourth column. The background class is the negative control, and it reads 0.44 to 0.46: background marks lie on stretches that are a little quieter than the displaced contexts. So about 0.05 of any value in the last two columns can come from the choice of the stretch.

- **The annotators put the event in the middle of the mark** for spikes, `pled` and eye movements (standard deviation of the peak time 0.15 s for spikes). The marks of `gped` have no such place: the peak is almost as probable at any time of the second.
- **Eye movements are the one class with a waveform of its own.** They are large, they lie on few channels, one spatial pattern times one waveform explains 83% of the energy of the second (44% for the controls), and two events of different patients correlate at 0.82 around the peak.
- **Spikes differ from the background by size and width, not by a shape of their own** (post hoc). The peak is 51 µV at the median (36 to 78) and 88 ms wide at half height; a background peak is 26 µV and 28 ms. In 0.2 s around the peak, two spikes of different patients correlate at 0.74 and two of one patient at 0.79, but a spike and a peak of a control correlate at 0.65, and two control peaks at 0.57. The mean of the spikes aligned at their peak (5.5 units) has the shape of the mean of the aligned controls (3.7 units).
- **The band of the model does not blunt the spikes** (post hoc). On the 103 gallery spikes, the width at half height is 88 ms in 1 to 30 Hz and 84 ms in 1 to 70 Hz, and the peak is 2% higher in the wider band. 40% of them are narrower than 70 ms. So most marked events of this class are sharp waves.
- **Periodic discharges are a state of the recording.** The measures of a marked second of `gped` equal those of its control, which is at least 10 s from every mark. The galleries show the pattern through the whole 8 s in the clear cases. A simple measure of repetition does not capture it: the largest autocorrelation at lags of 0.3 to 3 s is 0.29 for the event windows and 0.27 for the control windows, and above 0.5 in 10% and 15% of them (post hoc).
- **The marked second holds little of the energy.** The marked channels of the marked second hold 6% of the energy of the 5 s context for spikes, and 2.5% for `gped` and `pled` (controls: 3%, 2.2% and 1.8%).
- **The marks name a part of the channels.** A spike has 4 marked channels at the median, and the galleries show the same deflection on unmarked channels in most panels. My measure `extent` (channels at half of the peak) is not usable: half of a peak of 5 units is the level of the background peaks, so it counts 18 to 20 channels for every class but the eye movements.
- **One patient holds 35% of the `gped` events** (702 of 1,986). A spike patient has 3 events at the median.

**Recordings.**

- **One recording is not an EEG signal.** `b2c6041f` (cluster 202, 300 s, 88 artifact rows) has a scale of 4.7 mV, about 400 times the median of 11.9 µV, and a spectrum of equally spaced lines.
- **Two of the seven recordings of one patient (cluster 84) have spectra with lines at multiples of 12.5 Hz or of 5 Hz.** In the five others, the mains line holds 71% to 99.5% of the power in 1 to 100 Hz.
- **Mains interference** holds more than half of the power in 1 to 100 Hz on the median channel of 19 recordings (12 patients). The band of the manifest removes it; the band of 1 to 70 Hz needs its notch.
- **Flat signal** is rare: 3 recordings have flat seconds, at most 1% of the time of a channel.
- **Short loud stretches** (mean over median spectrum above 10 on the median channel) are in 26 recordings of 26 patients. None of them holds a spike or a `gped` mark, and one holds `pled` marks. So the recordings with heavy artifacts are those of the patients with background and artifact marks only.
- **The shape of the spectrum follows the class of the patient.** Recordings with epileptiform marks have 5 to 8 dB more power at 2 to 5 Hz, relative to their level, than recordings with none. Four of the ten most unusual shapes belong to `gped` recordings. A removal rule on the shape of the spectrum would remove patients by class.

**Loud segments (post hoc).** 537 of the 33,753 segments of 10 s (1.6%) have a median over the channels of the RMS above 3 units. They lie in 98 recordings, and 10 recordings hold 66% of them. None of the 446 segments with a spike, `gped` or `pled` mark is among them (17 of the 366 segments with an artifact mark are). The 99th percentile of the unmarked segments gives the same picture: no segment with an epileptiform mark is above it.

**Removal rules, adopted by the user on 2026-12-16.** Both name a technical defect and use no class label; the labels above only show what each rule costs. (1) Leave out the recording `b2c6041f`. (2) Leave out the segments of 10 s with a median channel RMS above 3 units. A score that is read with a rule must be read without it too.

How the rules are built (2026-12-16; run 002 below used them): `collect` takes `--exclude-recording` (a prefix of the ID, which must name one training recording) and `--max-segment-rms`. Both are off by default, and a run without them equals the run above.

- **The scale does not change.** The rule of the loud segments reads the study input, whose scale comes from all samples of the recording, as the manifest defines it. A robust scale is moved little by 1.6% of loud samples.
- **What uses the kept signal only:** the two spectra (the pieces of 2 s whose samples are all kept), the share of flat seconds, the tail measures of the amplitude, the events and controls (one whose marked second touches a loud segment is left out and counted), and the gallery.
- **What keeps every segment:** `segments.npz`, with a `loud` flag. The segment figures of `render` show the kept segments.
- **The rest of a recording that is shorter than one segment** has no value of the rule and is kept. A recording with less than 4 s of kept signal is left out and named in the record.
- **The gallery draw is made before the signal is read.** An event of the draw in a loud segment is left out and not replaced, so a class can have fewer events than its quota.
- **Not built:** the rules are in the exploratory analysis only. The exposure plans and the training inputs of the slice do not use them.

```bash
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_explore_tuev.py

PYTHONPATH="$PWD/src" nohup python scripts/explore_tuev.py collect \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-exploration-002 \
  --exclude-recording b2c6041f --max-segment-rms 3 > exploration-002.log 2>&1 &
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py render \
  --input artifacts/tuev-exploration-002 --output artifacts/tuev-exploration-002-figures
```

### Run with the removal rules (2026-12-16, `artifacts/tuev-exploration-002`)

The 12 tests of `tests/test_explore_tuev.py` passed on the HPC at commit 2dd9b40. The run used both rules. Its record of the rules equals the post-hoc read of run 001: one recording left out, and 537 loud segments in 98 recordings (1.6% of the segments; 92.5 of 94.0 hours stay).

| What the rules leave out | Count |
|---|---|
| Events with an epileptiform or an eye-movement mark | 0 |
| Artifact events | 61 in loud segments and 2 in the excluded recording, of 1,171 |
| Background events | 17 of 2,694 |
| Displaced controls | 53 in loud segments (artifact 21, background 23, `pled` 6, eye movements 2, spikes 1) and 2 in the excluded recording |
| Gallery events | 3 artifact events, not replaced |

- **The event reads do not change.** For spikes, `gped`, `pled` and eye movements, the counts and the medians of every event measure equal those of run 001; the medians of their controls move by at most 0.03 units. For artifact events, the 95th percentile of the peak falls from the clip (50 units) to 28.
- **The quality measures improve at fixed limits** (the same 338 recordings, run 001 against run 002):

| Recordings with | Run 001 | Run 002 |
|---|---|---|
| Mean over median spectrum above 10 on the median channel | 27 | 4 |
| The same ratio above 3 | 57 | 26 |
| More than 0.1% of the samples at the clip on the median channel | 21 | 3 |
| A kurtosis above 100 on the median channel | 43 | 14 |
| A flat second on a channel | 3 | 1 |

- **The list of channels at more than 5 robust deviations is no measure of this change.** It counts 260 channels for the kurtosis after the rules and 125 before, because the rules make the bulk of the distribution narrower and the limit moves with it. Fixed limits, as in the table, compare two runs.
- **The spectra change only by the missing recording.** The figures use the median spectrum, which a few loud pieces do not move. The two recordings of cluster 84 with equally spaced lines stay the most unusual shapes.
- **The rule does not see one loud channel, by its design.** 557 kept segments (1.7%) in 144 recordings have a channel with an RMS above 10 units, on 2 channels at the median. The ear pair `A1-T3` and the frontal polar pairs hold most of them. One of these segments has a `pled` mark and none a spike or `gped` mark.

**A defect of the rule of the loud segments, found in this run.** The rule reads the study input, which has one scale per channel for the whole recording. In a recording whose level changes for a long time, the scale follows the quieter part, and the rule then removes the other part as loud. The images of the loudest recordings of run 001 (`segments_loudest.png`) show this for the three recordings that lose most:

| Recording (cluster) | Length | Left out | What the image shows |
|---|---|---|---|
| `f3ee33aa` (146) | 3,136 s | 34% | About 1,700 s at a very low level with short bursts, then a steady higher level on all channels to the end. The rule removes much of the second part. Its scale is the smallest of the corpus (3 µV) |
| `dbd0ab66` (183) | 601 s | 35% | A quiet first half, then a loud second half on most channels |
| `a1848558` (13) | 5,524 s | 26% | About 1,700 s with alternating loud and quiet segments, a normal middle, then again an alternating pattern over a very low level |

Ten recordings hold 66% of the loud segments, and 8 recordings lose more than 10% of their time. So most of what the rule removes is long stretches of a few recordings, and not short artifacts spread over the corpus. I cannot say from the energy alone what these stretches are: a long artifact, a change of the recording conditions, or a state of the brain such as a suppressed background with bursts. None of these recordings holds an epileptiform mark, so the event reads lose nothing. For a model that learns the background, the rule removes these states. After the rule, `f3ee33aa` is still the most unusual recording (ratio of mean to median spectrum 747 on the median channel, against 92 before), because the removal leaves its quiet part with its short bursts.

**What follows.** The rule is safe for the marked events, which was its test. Its meaning for the unmarked signal of the recordings with a long change of level is open until a person sees the traces.

**Trace view (built 2026-12-16; its run is below).** `traces` stores windows of recordings that are named by a prefix of their ID, also where no mark is, and `render-traces` draws them. With no time given, it takes 8 windows of 20 s for a recording: 4 around segments that the rule leaves out and 4 around segments that it keeps, each group spread over the recording. The choice uses the energy of the study input and the time only. `--at` gives the start of a window in seconds instead. A figure of a recording has its energy image on top, with the loud segments, the marks and the places of the windows, and the windows below with all channels. The part of a window that the rule leaves out has a colored background. The row spacing of a window follows its own signal and is in its title. There is one figure in 1 to 70 Hz and one in the study input.

```bash
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_explore_tuev.py

# the three recordings that lose most, and the two with equally spaced spectral lines; some minutes
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py traces \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-traces-001 \
  --recording f3ee33aa --recording dbd0ab66 --recording a1848558 \
  --recording f25e28f9 --recording 0b1e1fbf
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py render-traces \
  --input artifacts/tuev-traces-001 --output artifacts/tuev-traces-001-figures
```

### Traces of five recordings (2026-12-16, `artifacts/tuev-traces-001`)

The 14 tests passed on the HPC at commit 3b410f7. The run stored 8 windows of 20 s for each of five recordings. I read the figures myself; I am not a clinical reader of EEG, so every name of a pattern below is my reading and not a finding. The reads marked "post hoc" come from `artifacts/tuev-exploration-002-posthoc.py` (not in the repository).

| Recording (cluster) | What the windows show | What the rule of the loud segments does there |
|---|---|---|
| `f3ee33aa` (146) | The first 28 minutes are almost flat: 0.6 to 0.8 µV on the median channel, with artifacts on two channels. From about 2,000 s the signal looks like a continuous EEG of low amplitude (4 to 8 µV), with a rhythm near 6 Hz | **Wrong.** It keeps the flat part and removes the part that looks like EEG. None of its 108 loud segments is above 20 µV |
| `a1848558` (13) | Large swings and saturated steps on all channels in the first 28 minutes, with normal stretches between them; square pulses of more than 1 mV on all channels at the end. Near 4,100 s: complexes every 1.3 to 2 s over a very low level. Near 5,490 s: a rhythmic activity that grows over some seconds | **Right for the artifacts.** 141 of its 143 loud segments are above 20 µV. It keeps the stretch with the repeated complexes, which holds no mark |
| `dbd0ab66` (183) | Fast activity of large amplitude and large swings on many channels through the whole recording, denser in the second half (up to 11 mV) | **Partly.** It removes the second half; the first half that it keeps is also heavy with artifacts |
| `f25e28f9` (84) | A regular oscillation of constant amplitude (about 40 µV, near 12.5 Hz) on the channels of the electrode C3 for the first 175 s. It stops within a second, and an ordinary low signal follows | Nothing: the oscillation holds half of the recording, so it sets the scale |
| `0b1e1fbf` (84) | An ordinary signal at the start; from about 165 s a regular oscillation on the channels of C3 and some others, near 5 Hz and later faster | Nothing, for the same reason |

- **The regular oscillation of cluster 84 is of technical origin.** Its amplitude is constant, it sits on one electrode, its frequency changes in steps, and it starts and stops within a second. What produces it I do not know; a stimulation procedure is a guess. In the spectrum of a channel it gives lines 30 dB above their neighbors on all channels. No other recording has a line above 12 dB on three channels, and the next ones in that list are `gped` recordings with a line at 2 to 3 Hz from their periodic discharges (post hoc). So a limit of 15 dB separates these two recordings, and a limit near 10 dB would remove patients with periodic discharges.
- **The rule of the loud segments needs an absolute level** (post hoc). The level of a segment in microvolts is the RMS of the study input times the scale of its channel, as a median over the channels. Over the corpus it is 7.4 µV at the median and 20 µV at the 95th percentile. Of the 537 loud segments, 40% are below 20 µV and 21% below 10 µV. Most of them belong to `f3ee33aa`.

| Rule | Segments | Recordings | Of `f3ee33aa` | Of `a1848558` | Of `dbd0ab66` |
|---|---|---|---|---|---|
| Relative: above 3 units (adopted) | 537 (1.6%) | 98 | 108 | 143 | 21 |
| Relative, and above 10 µV | 423 (1.3%) | 96 | 0 | 143 | 21 |
| Relative, and above 20 µV | 324 (1.0%) | 69 | 0 | 141 | 21 |
| Relative, and above 30 µV | 250 (0.7%) | 45 | 0 | 126 | 21 |
| Absolute alone: above 50 µV | 217 (0.6%) | 33 | 0 | 101 | 18 |

No variant removes a segment with a spike, `gped` or `pled` mark. An absolute limit alone at 30 µV would remove one segment with a spike mark and one with a `gped` mark, and up to 97% of one recording, so it is the worse rule.

- **Segments with almost no signal** (post hoc). 381 segments (1.1%) have a level below 2 µV, and ten recordings hold 99% of them: `f3ee33aa` (149), `78ad874d` of cluster 49 (96), `a1848558` (84) and `2a637e3c` of cluster 20 (all its 34 segments, median 0.65 µV). The study input divides by the scale of the recording, so a model sees this noise at the size of an EEG. I do not propose a rule: in `a1848558` these segments lie between the repeated complexes, and a very low level can be the state of the brain and not a defect.
- **A recording with background marks only is not free of patterns.** `a1848558` holds 176 background rows and 6 artifact rows, and its unmarked signal shows repeated complexes over a very low level and a rhythmic activity that grows. If a clinical reader confirms this, the recordings of the patients with background marks only are no clean negatives for the epileptiform classes. The scan of the Events corpus protocol took its alarm threshold from such recordings.
- **A defect of the build:** the rest at the end of a recording that is shorter than one segment is kept with no check. In `a1848558` these last 4 s hold the square pulses.

**What I propose, as decisions of the user.** (1) The rule of the loud segments gets a second condition: a level above 20 µV. The value is the 95th percentile of all segments, and I chose it after this read, so it is post hoc. (2) The two recordings `f25e28f9` and `0b1e1fbf` are left out by name, like `b2c6041f`. (3) The rest at the end of a recording is read as a segment of its own. (4) No rule for the segments with almost no signal.

### Amended removal rules (decision of the user, 2026-12-16)

The user adopted two of the four proposals above. The two others stay open: the rest at the end of a recording is still kept with no check, and there is no rule for the segments with almost no signal.

| Rule | Before | Now |
|---|---|---|
| Recordings left out by name | `b2c6041f` | `b2c6041f`, `f25e28f9`, `0b1e1fbf` |
| Loud segment | Median channel RMS above 3 robust units | The same, and a level above 20 µV |

The level of a segment is the median over the channels of its RMS in microvolts: the RMS of the study input times the scale of the channel (`segment_level`). `collect` and `traces` take `--min-loud-level-uv`; it needs `--max-segment-rms`. `segments.npz` now holds the level of every segment (`level_uv`). The value of 20 µV is the 95th percentile of the level over all segments of run 002, chosen after the traces were read, so it is a post-hoc choice.

**Expected for the next run, stated before it:** 336 recordings read; 324 loud segments in 69 recordings (I applied the new rule function to the stored segment table of run 002 and got these counts); no loud segment in `f3ee33aa`, 141 in `a1848558` and 21 in `dbd0ab66`; no event with a spike, `gped`, `pled` or eye-movement mark left out.

```bash
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_explore_tuev.py

PYTHONPATH="$PWD/src" nohup python scripts/explore_tuev.py collect \
  --root "$DATA_DIR/v2.0.1/edf" --manifest artifacts/tuev-manifest-clip50-001 \
  --output artifacts/tuev-exploration-003 \
  --exclude-recording b2c6041f --exclude-recording f25e28f9 --exclude-recording 0b1e1fbf \
  --max-segment-rms 3 --min-loud-level-uv 20 > exploration-003.log 2>&1 &
PYTHONPATH="$PWD/src" python scripts/explore_tuev.py render \
  --input artifacts/tuev-exploration-003 --output artifacts/tuev-exploration-003-figures
```

**Limits.** The gallery holds 48 events per class, so the reads of width, similarity and repetition rest on 48 events for `gped` and `pled`. The displaced control is no clean background for the periodic classes, as the measures themselves show. The cluster of a patient and its class are confounded, so every difference between classes at the level of a recording can be a difference between patients. All post-hoc reads were chosen after the figures.

## Validation Status and Acceptance

Local checks cover Python syntax, Ruff, mypy on the package, import isolation, TOML parsing, and static review. Mypy uses the configured missing-import handling, so it does not check the calls into Torch, MNE or Polars; repeat it with the installed HPC dependencies. The suite of 133 tests passed on the HPC on 2026-11-24 (`python -m pytest -q`, 133 passed in 9.77 s; Python 3.12.15, MNE 1.13.2, NumPy 2.3.5, SciPy 1.17.1, Polars 1.44.2). The tests cover annotation policies, channel mapping, resampling timing, split leakage, manifest integrity, dataset collation, normalization masks, cache integrity, cluster kinds, stratified folds, row weights, the conflict rules and report, displaced controls, identical EDF files, the runtime scopes, the two audit scripts and the comparison adapters.

Corpus checks done on TUEV v2.0.1 (the numbers are in the comparison plan, section "Audit of the manifests"):

- The counts of rows, intervals, recordings and clusters match the corpus, and the kept events match the conflict rule (`scripts/audit_manifest.py`).
- Every context starts at the sample that the rule gives, no kept example leaves its recording, every displaced control keeps its distance, and every row of the channel matrices agrees with the electrode names.
- The signal audit passes for the band, the scale, the timing and the channel order (`scripts/audit_signals.py`). It fails its fixed rule for the artifact class; the plan records why this describes the class and not the pipeline.

Still open: the identity evidence of the evaluation sessions rests on the corpus documentation, filtering near recording boundaries was not inspected, the fixed channel profile as a second input level is decided by the scale audit and not implemented, and the patient-balanced training sampler does not exist yet.
