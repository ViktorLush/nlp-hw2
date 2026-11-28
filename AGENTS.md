# Experiments in this directory

This is the DimASR mmBERT research code. The entry point is `notebooks/03_mmbert_experiments.ipynb`. Implementation lives in `src/`. `configs/default.yaml` is the only configuration.

Do not modify the official DimABSA2026 checkout. Locally it is the sibling directory `../DimABSA2026`, pinned at `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`.

Do not start a `full` training run unless the user asks for it. `synthetic` and the unit tests are the checks that can run locally. Do not invent development or test scores.

Test gold is never stored, never used as a feature, and never used to choose a model. A corrector trained on frozen-small residuals is not applied to mmBERT-base. `synthetic` and `smoke` must not write `submission.zip`.

New work goes through `src/`. The notebook only calls those functions.
