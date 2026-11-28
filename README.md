# DimASR mmBERT experiments

Regression-head experiments for SemEval-2026 Task 3, Subtask 1. One frozen mmBERT encoder, five heads, one trainer, then cross-lingual consistency, grouped out-of-fold predictions, residual correction and an optional mmBERT-base fine-tune.

The official `DimABSA2026` checkout is not part of this project and is not modified. Locally it sits next to this directory at `../DimABSA2026`, pinned to commit `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`. Set `DIMASR_DATA_ROOT` if the checkout is somewhere else. If neither is present, a full or smoke run clones that commit.

`synthetic` is the default. It runs the whole pipeline on a tiny stand-in encoder and does not produce a DimASR score. `smoke` is a small slice of the real corpus. `full` is the real training run.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code was checked with torch 2.15 and transformers 5.24. A CPU environment is enough for `synthetic` and for the unit tests. `full` uses CUDA when it is present, and Apple MPS otherwise. The frozen encoder and the heads run in FP32 on MPS. The CUDA FP16 scaler is used only for base fine-tuning on NVIDIA GPUs.

```bash
python -m pytest tests -q
```

## Train the frozen encoder on a Mac

This is the mmBERT-small benchmark: one frozen encoder, then the five regression heads. It does not include mmBERT-base fine-tuning. The machine needs Apple Metal. This repository was prepared next to the pinned data checkout.

1. Open a terminal in `dimasr-mmbert`.
2. Create the environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Check that PyTorch sees the GPU:

```bash
python -c "import torch; print('mps', torch.backends.mps.is_available())"
```

The line must print `mps True`.

4. Confirm the data checkout is the sibling directory `../DimABSA2026` and that `git -C ../DimABSA2026 rev-parse HEAD` prints `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`.
5. Run the offline wiring check first:

```bash
python -m pytest tests -q
```

6. Open `notebooks/03_mmbert_experiments.ipynb` with the working directory set to `dimasr-mmbert`. In the first cell set `MODE = "smoke"` and run all cells. The log must contain `Feature device: mps` and `Head training device: mps`. Smoke uses a few records from each dataset. Its errors are not a DimASR score.
7. For the real frozen-encoder training, set `MODE = "full"` and run the cells through residual correction. Stop before the cell **mmBERT-base fine-tuning**. That later cell loads a second, larger encoder. `full` downloads `jhu-clsp/mmBERT-small` at revision `cb354c22829c363bc11a8fbd6dca095259b87b31` on the first feature extraction, then trains H1–H5 for 30 epochs on three seeds.
8. If extraction runs out of memory, set `eval_batch` in `configs/default.yaml` from 32 to 8 and start a new run. Cached features from another batch size must not be reused; a new run directory is created automatically.

Artifacts are written under `runs/`. The notebook prints that path after data preparation.

## Run the experiment

Open `notebooks/03_mmbert_experiments.ipynb` and run all cells. The first cell sets the mode:

```python
MODE = "synthetic"  # synthetic | smoke | full
```

`DIMASR_MODE` overrides that value when the notebook does not pass `mode=` itself. `DIMASR_DATA_ROOT` points at a Subtask 1 directory when the pinned checkout is not at the default path. `DIMASR_WORK_ROOT` chooses where artifacts are written. On Kaggle the default is `/kaggle/working/dimasr_runs`. Otherwise artifacts go to `runs/`, which is gitignored.

No intermediate files have to be copied between stages. Each stage reads the previous return value, and everything is also written under the same run directory.

## Kaggle

1. Add this repository and the pinned DimABSA Subtask 1 files. The first data call uses `DIMASR_DATA_ROOT` or `/kaggle/input` when either is present, and otherwise clones commit `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`.
2. Install `requirements.txt` if the kernel does not already have the packages. CatBoost is used for residual correction.
3. Set `MODE = "smoke"` for a short real-data pass, or `MODE = "full"` for the training run. `full` needs a GPU. Smoke numbers are not comparable to a full run.
4. Run all cells. `smoke` does not download mmBERT-base: the base stage uses a tiny stand-in. `full` loads `jhu-clsp/mmBERT-base` at `c5955035435e2bf121cde7f3c8863ef52ff35d82`.
5. The competition ZIP is written only in `full` mode, from the fine-tuned base model, after the dev comparison. It is not written from the frozen-small benchmark and it is not written in `synthetic` or `smoke`.

## Modules

| Module | Responsibility |
|---|---|
| `src/data.py` | Load and validate the ten datasets, drop train NULL and out-of-range VA, ignore test gold, align RU/UK/TT, build grouped folds |
| `src/encoder.py` | Pinned mmBERT loading, pair masks, CLS plus aspect-mean pooling, feature cache |
| `src/heads.py` | H1–H5 |
| `src/losses.py` | Global LogSigma and the cross-lingual consistency penalty |
| `src/training.py` | The shared head trainer and mmBERT-base fine-tuning |
| `src/evaluation.py` | Official-contract macro VA RMSE and the prediction table |
| `src/cross_validation.py` | Grouped out-of-fold predictions with a fixed epoch budget |
| `src/ensemble.py` | Equal-weight average of aligned predictions |
| `src/correction.py` | Bias shrinkage, Ridge, random forest and CatBoost |
| `src/visualization.py` | Comparison and history plots |
| `src/submission.py` | The ten-file `subtask_1/pred_*.jsonl` ZIP |
| `src/utils.py` | Configuration, seeds, run directories |

`configs/default.yaml` is the only experiment configuration. A mode overlay changes the budget. It does not change the head definitions or the full-run hyperparameters.

## H5 ablations

Five independent experiments use the frozen mmBERT-small cache and the H5 head. They do not combine CCC, consistency, translation and a modified LogSigma, and they do not fine-tune the encoder. Notebooks:

- `notebooks/04_loss_ablation.ipynb`
- `notebooks/05_catboost_correction.ipynb`
- `notebooks/06_logsigma_ablation.ipynb`
- `notebooks/07_consistency.ipynb`
- `notebooks/08_frozen_translation.ipynb`

The methodology is in `DIMASR_RESEARCH_LOG.md`. The notebooks cache train, development and test features before the encoder is released. The default mode is `synthetic`. `full` uses seeds 42 and 123 and is the only mode that writes a submission ZIP. Test labels are never read.

## Heads and schedule

All five heads read the same cached `[N, 2D]` features and a learned dataset embedding. H1 is the v2 dual residual head. H2 routes each example to one language branch. H3 adds a zero-initialized language residual in logit space. H4 mixes six projected streams with a row-stochastic matrix. H5 is a dense two-gate mixture of two shared experts and six language experts.

The frozen-small benchmark uses seeds 42, 123 and 2026, batch 128, 30 epochs, patience 5, head learning rate `3e-4`, LogSigma learning rate `1e-3`, and the square-root dataset sampler. Selection uses the macro of per-dataset VA RMSE. H1 is always kept. A mean gap below `0.005` prefers the smaller head.

Base fine-tuning starts from fresh head weights. The head warms up for 2 epochs at `1e-4` while the encoder is frozen, then joint training uses encoder `2e-5`, head `1e-4` and LogSigma `1e-3`. A later stage replaces the previous one only when its live development score is strictly better.

## What a synthetic run is

`synthetic` builds ten tiny datasets, runs every stage, and checks that a submission ZIP is refused. Printed RMSE values from that run are wiring checks. They are not development or test scores.
