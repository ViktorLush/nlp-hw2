# DimASR — corrected Python modules

This package replaces the 14 uploaded modules in `src/`. It does not replace the official DimABSA2026 repository, YAML files or notebooks. Copy/merge `src/` into the repository root, preserving any other local modules. Existing ablation entrypoints are unchanged.

## Changes

- `ablation.py`: complete checkpoint identity (settings, row and feature hashes, relevant source code, environment/device and artifact hashes), explicit sampling alpha, effective per-experiment configuration, expanded per-dataset metrics, official dev evaluator calls in full mode, mandatory full-mode test export, corrected dev/test inference and corrector reload checks. Full ablations use seeds 42 and 123.
- `correction.py`: coverage-aware group splits for both meta-validation and inner early stopping; split-specific normalized dataset weights; consistent missing-category handling; CB2 availability checks; refit all evaluated correctors on all permitted OOF rows after selection, preserving eta and selected tree counts; serializable correction artifacts.
- `cross_validation.py`: five-fold OOF with optional fold-local early stopping (enabled by the H5 correction runner), fixed split seeds across model seeds, per-fold partition manifests and outer-group isolation. Tiny synthetic subsets can explicitly fall back to a fixed schedule if inner validation is impossible; full mode cannot.
- `losses.py` and `training.py`: preserved corrected global/group LogSigma formulas; per-dataset/axis CCC coverage, active-batch fractions and weighted contributions; minimum eight rows and nonconstant targets; fail if an enabled CCC axis never activates in full mode. Isolated consistency-pass dropout RNG and logged its contribution.
- `translation.py`: lexical token-boundary aspect alignment, conservative rejection of potentially truncated translations, target conditioning with original row identities, per-language coverage, explicit error propagation, generation provenance. Original features and predictions are retained exactly for failed/unchanged translations. NLLB is released before translated encoding. The fake translator is synthetic-only.
- `encoder.py`: automatic test features when full export is requested, safer cache identity, no reuse of unverified externally supplied encoder states, deterministic synthetic encoder, RoPE verification for old/new Transformers configurations.
- `data.py`: sentence-token fragmentation uses sentence word count; word count is unavailable (not a pretend segmentation) for Chinese/Japanese; synthetic fixtures exercise accepted translation routing.
- Other modules are unchanged. Existing ensemble and fine-tuning code is retained for compatibility, but is not called by these five ablation runners.

## Run in the existing repository

Use the existing YAML and notebooks. Ensure the full configuration selects frozen `mmbert-small`, 30 maximum epochs, patience 5, batch size 128, seeds 42 and 123, five OOF folds, `export_submission=True`, and the approved optimizer/CatBoost settings. The ablation runner forces the two full-mode seeds and checks five OOF folds for correction. The actual YAML and new notebooks were not supplied for this edit.

Typical notebook setup (after the existing `load_config` call):

```python
from src.data import prepare_data
from src.encoder import extract_features
from src.ablation import run_loss_ablation

data = prepare_data(config)
config = data["config"]
features = extract_features(data, config, splits=("train", "dev", "test"))
results = run_loss_ablation(data, features, config)
```

Other independent entrypoints: `run_logsigma_ablation`, `run_consistency_experiment`, `run_correction_experiment`, `run_translation_experiment`. Full output ZIPs are in `<run_dir>/submissions/`, one per available variant and seed. The full runner requires export enabled; synthetic and smoke modes never create a competition ZIP. In the correction test CSVs, raw and corrected columns are retained; ZIPs use corrected columns. `load_corrector(path, expected_predictor=...)` verifies the saved predictor identity when provided; only load trusted local pickle files.

## Verification

Run `python test_ablation_smoke.py` from repository root with PyTorch, NumPy, pandas, SciPy, scikit-learn, PyYAML, tqdm and CatBoost installed. This is a self-contained synthetic CPU check, not a real-model smoke run. It does not require the official repository or YAML. The test script is included; its completed output summary is in `TEST_RESULTS.txt`.

All five runners completed, actual CatBoost fitting and serialization/reload checks passed, CCC was active in an actual synthetic batch-128 training run, five-fold OOF with inner validation preserved all group partitions, reuse rejected changed LR/features, translation tests exercised accepted routing/rejected aspect and propagated OOM, synthetic ZIP structure and full-count/smoke guards passed.

## Limitations

Real mmBERT-small, the pinned NLLB revision/download, GPU training, official evaluator parity on the actual release, actual data and real competition submission generation have not been executed in this environment. Run real smoke first. Lexical aspect matching is intentionally conservative and does not establish semantic/emotional equivalence. Inspect translation coverage and manually audit examples. OOF heads have less training data than the final head (roughly 64% in an 80% outer-fit / 80% inner-fit design), so residual-distribution shift remains possible. Meta-validation on pooled OOF predictions is model-selection evidence, not fully nested stacking validation. Official dev is also used to choose neural checkpoints; do not treat it as an untouched independent test. No hidden test labels are used for tuning. Do not select variants by CodaBench scores.
