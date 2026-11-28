# Changelog

The experiment moved out of the three mmBERT notebooks into importable modules. The head definitions, the LogSigma loss, the frozen-small schedule and the base fine-tuning schedule are the ones already implemented in those notebooks.

## Structure

- `src/` holds data, the encoder, H1–H5, the shared trainer, evaluation, grouped OOF, the equal-weight ensemble, residual correction, plots and submission export.
- `configs/default.yaml` is the only configuration. `synthetic`, `smoke` and `full` change the budget, not the model.
- `notebooks/03_mmbert_experiments.ipynb` only calls those functions. One run directory carries every artifact, so OOF predictions are not copied by hand into the correction step.
- The pinned DimABSA2026 checkout stays outside this directory and is unchanged.

## Corrections

- A zero consistency weight no longer backpropagates a zero penalty. A zero gradient would still have been an AdamW update for branches that appear only in the triplet forward.
- Frozen refinement of the base model continues from the selected head and creates a new optimizer. The previous call trained a freshly initialized head.
- Warmup and joint training are compared with the same live development predictions.
- Out-of-fold training checks that a connected group does not sit on both sides of a fold, and it still ignores the outer fold when choosing the epoch.
- Residual correction reads the canonical `pred_*_raw` columns, refuses gold and row identifiers as inputs, chooses eta on a group holdout, and only then scores development predictions. Development rows are not used to fit the corrector.
- Equal-weight ensembling requires the same row keys and the same fold ids.
- `synthetic` and `smoke` raise if asked to write the competition ZIP.

## Not run

No full training run was started. No mmBERT weight file was loaded. The tests do not produce a DimASR score.
