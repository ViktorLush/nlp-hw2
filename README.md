# DimASR MMoE-RC

The canonical local notebook [notebooks/final_solution.ipynb](notebooks/final_solution.ipynb) runs the complete selected system: fully fine-tuned `jhu-clsp/mmBERT-base`, the H5 Multi-gate Mixture of Experts head, Global LogSigma, and optional CatBoost residual correction. It predicts aspect-conditioned Valence/Arousal in [1,9] for SemEval-2026 DimABSA Track A Subtask 1. There is no ensemble or historical checkpoint dependency.

The encoder is pinned to `c5955035435e2bf121cde7f3c8863ef52ff35d82`. The immutable sibling `../DimABSA2026` is pinned to `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`; the loader checks all thirty data files and the evaluator hash. An absent checkout is fetched automatically. Set `DIMASR_DATA_ROOT` to an **official repository checkout** at that commit. The tokenizer/model download is automatic when absent; `offline: true` requires an existing Hugging Face snapshot.

Use Python 3.14 with the exact versions in `requirements.txt`, verified in the existing macOS arm64 environment. A fresh dependency installation and other Python/OS combinations have not been tested.

```bash
cd dimasr-mmbert
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name dimasr-mmoe --display-name 'DimASR MMoE-RC'
```

Open the notebook in Jupyter or VS Code, select that kernel, and run all cells. It finds the project root from either the project, its parent, or `notebooks/`. The source package is required alongside the notebook; a notebook with missing modules is not self-contained. The optional dependency-installation cell can install the same requirements in a fresh notebook kernel.

For Kaggle, upload [notebooks/kaggle_training.ipynb](notebooks/kaggle_training.ipynb), enable Internet and a GPU, then Run All. It clones `https://github.com/ViktorLush/nlp-hw2.git` at the verified final-pipeline commit `a117e40957001e798bd68a77b3cc22ac3182ae19`, installs its Kaggle dependency profile while retaining the preinstalled CUDA PyTorch, and calls the same pipeline functions. The additional notebook was explicitly requested after the original single-notebook reconstruction.

The Kaggle notebook defaults to `MODE="full"`, `ACTION="train"`, CUDA and the same FP32/configured schedule. Set `MODE="smoke"` for a wiring check. The pinned repository already contains all required pipeline modules; uploading this standalone bootstrap notebook does not require pushing it to GitHub first. Setup can request a kernel restart if it replaces an already imported package. Kaggle execution/CUDA compatibility has not been tested locally.

Kaggle documents a [20 GB saved-output limit](https://www.kaggle.com/docs/notebooks). Training checkpoints, clone, data and downloads therefore use `/kaggle/tmp/dimasr`; compact output is copied to `/kaggle/working/dimasr_outputs/<run>/`. Completed snapshots retain selected models, correctors, diagnostics, predictions and the final ZIP, while omitting duplicate stage weights. On ordinary training errors/manual interruption, a snapshot also retains stage checkpoints for the unfinished seed. Hard session termination cannot run that snapshot handler. Save/download the outputs before ending the session; full training may exceed a session's runtime quota. To continue, attach a saved run as Kaggle input, set `RESUME_FROM` to its run folder, and choose `ACTION="train"` or `"inference"` with the same environment/configuration.

The local notebook defaults to smoke. It loads **real mmBERT-base** on small real-data subsets, runs A/B/C for one epoch each for both seeds, calibrates, checks official scoring, and saves test subset predictions. It cannot generate a competition archive. It is still the full-size base model; allow several GB of RAM and roughly 30 GB of free disk for two-seed resumable checkpoints, plus the pretrained download cache (the retained verification smoke artifacts occupy about 21 GB). Unit tests use small stand-ins only under `tests/`.

```bash
# Same module path as the notebook, convenient for a terminal smoke run:
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m src.pipeline --mode smoke --device cpu
# Meaningful contract, training, correction and export tests:
python -m pytest tests -q
# Include the optional cached real base forward/backward test:
HF_HUB_OFFLINE=1 DIMASR_TEST_REAL_MODEL=1 python -m pytest tests -q
```

For full training, set `MODE="full"`, `ACTION="train"` in the notebook and choose `DEVICE="auto"`, `"mps"`, `"cuda"` or `"cpu"`. Alternatively:

```bash
python -m src.pipeline --mode full --device mps
```

This deliberately starts the expensive full run. It was **not** launched during reconstruction. CPU full mode is supported but slow. MPS and CPU use FP32; CUDA FP16 is an explicit configuration option, with FP32 available as fallback. SDPA and activation checkpointing avoid a FlashAttention dependency. MPS/CUDA training has not been validated here.

`configs/final.yaml` centralizes the schedule, microbatch, device, precision and correction settings. Default effective batches are 32/32/128, with microbatch 4. The sampler uses actual neural-training frequencies, alpha 0.5. AdamW excludes biases, norms and LogSigma from decay. The scheduler advances only after successful updates; final partial accumulation windows use their actual example count.

Official preprocessing yields 36,432 train, 3,267 dev and 16,186 test aspects. Counts are diagnostics, not forced row filters. We skip 2,634 training NULL aspects and quarantine three invalid training VA annotations. We exclude 40 training rows in 26 connected components overlapping official evaluation text, leaving the common manifest:

| Partition | Aspects | Use |
|---|---:|---|
| Neural training | 29,112 | A/B/C fitting |
| Neural validation | 1,820 | Checkpoint selection, early stopping |
| Calibration | 5,460 | Residual correction fitting and selection |

Connected groups join sentence aspects, normalized text duplicates across datasets, and structurally verified RU/UK/TT translations. Official dev/test remain intact. Both independent seeds (42,123) share this manifest. Data auditing records all overlap exclusions and per-dataset counts.

Aspect-first pairs preserve the complete aspect under truncation (maximum 192). The contextual CLS and aspect-sequence mean each have width 768; the 32-dimensional trainable dataset embedding makes the head input 1,568. H5 projects to 256, uses eight residual experts of width 128, and combines all experts through independent V/A gates. The original +0.5 own-language logit prior and zero-initialized gate projections are preserved. Outputs use `1+8*sigmoid`. LogSigma learns two global task weights, not per-example uncertainty.

A freezes the encoder; B trains every encoder parameter and restores its best internal-validation checkpoint; optional C continues the same trained head with a frozen encoder. C is retained only when it beats B. B is never replaced by frozen warmup; a worse-than-A result is explicitly reported. The selected neural model freezes permanently before calibration. No frozen feature caches are used, avoiding stale representations across stages.

Calibration compares raw, dataset bias, and F1/F2/F3 CatBoost with natural/balanced weighting on common grouped outer folds. Inner groups choose tree counts; PCA is fitted only to the fitting rows at each level. Small smoke folds disclose a fixed-schedule fallback; full mode requires five outer folds with dataset coverage and valid inner groups. The fixed refit tree counts are the medians of inner-selected counts. Independent V/A eta values are selected jointly using official combined Macro RMSE; zero preserves raw predictions. Saved correctors bind to the exact neural checkpoint and include feature/preprocessing schemas and artifact hashes.

Each seed's single calibration-selected candidate is checked once against its raw official dev output. Correction survives only when it improves that same-seed dev Macro RMSE. The seed with the best retained dev metric wins (ties:42). Dev is model-selection data, not an independent quality estimate. Lowercased duplicate aspects use the last exported prediction, with original identities retained and two-decimal predictions scored. Macro RMSE is the mean of ten per-dataset two-dimensional VA RMSEs; it is not pooled coordinate RMSE.

Runs use deterministic paths `runs/final/<mode>_<identity>/`. Rerunning with identical code/config/data/environment resumes compatible stages. Every epoch boundary saves model, optimizer, scheduler, scaler and RNG. An interrupted partial epoch restarts from its preceding boundary. Changes to source code, dependencies, device, tokenizer/model revisions, seed or partitions reject stale reuse. Moving to a different environment requires deliberate revalidation and may require a new run.

```bash
# Resume: use identical config/mode/device and the printed run directory.
python -m src.pipeline --mode full --device mps --run-dir runs/final/full_<identity>
# Completed checkpoints + correctors: evaluate and export without training/refitting.
python -m src.pipeline --mode full --device mps --action inference --run-dir runs/final/full_<identity>
```

Equivalent notebook settings are `RUN_DIR="..."` and `ACTION="train"` or `"inference"`. Environment overrides: `DIMASR_MODE`, `DIMASR_ACTION` (notebook), `DIMASR_DEVICE`, `DIMASR_RUN_DIR` (notebook), `DIMASR_DATA_ROOT`, `DIMASR_WORK_ROOT`.

Expected full-run outputs (not generated by smoke):

```text
runs/final/full_<identity>/
  partition_manifest.csv, data_audit.json, run.json, selection.json
  seed42/                         # also seed123/
    A/, B/, C/                    # best.pt, latest.pt, history.json
    selected.pt, training_summary.json, model_provenance.json
    correction/                   # folds, held-out residuals, selection, saved corrector
    dev_predictions.csv, test_predictions.csv, dev_decision.json
    official_dev_raw/, official_dev_candidate/
  submissions/seed42_raw.zip       # also seed123_raw.zip
  submissions/seed42_corrected.zip # only if selected on calibration; same for seed123
  final_submission.zip
  submission_manifest.json
```

All archives contain exactly `subtask_1/pred_<dataset>.jsonl` for the ten datasets. The code validates every ZIP entry after reopening it, including IDs, original aspect order/duplicates, schema, finite [1,9] values, rounding and full coverage. The final manifest records data/partition/model identities, seed, correction, selected dev metric and ZIP hash. Full test output contains no labels. No archive is uploaded automatically. The course competition webpage could not be retrieved in this environment, so any additional course-specific packaging rule still needs checking before upload.

The active source tree is:

```text
configs/final.yaml
src/{data,encoder,heads,model,losses,training,correction,evaluation,submission,pipeline,utils}.py
notebooks/{final_solution,kaggle_training}.ipynb
tests/{conftest,test_data,test_model,test_training,test_correction,test_export,test_pipeline,test_kaggle_notebook}.py
scripts/package_solution.py
README.md, AUDIT.md, AGENTS.md, requirements.txt, pytest.ini, .gitignore
```

`python scripts/package_solution.py` creates `runs/solution_source.zip` with notebook, modules, config, tests and instructions. The official data is fetched by pinned commit and pretrained weights by pinned revision; neither is bundled. Existing ignored historical `runs/mmbert_*` are preserved but never searched or loaded. Historical source/notebooks are recoverable from Git commit `8048d7c` and the pre-reconstruction archive documented in [AUDIT.md](AUDIT.md).

The assignment separately requires the course-template report, a comparable baseline result, experiment/error discussion, and a successful CodaBench submission identifier/score. This focused reconstruction does not satisfy those reporting/upload obligations. See the two assignment PDFs in `../info/`; package the modular notebook rather than submitting it without its imports.
