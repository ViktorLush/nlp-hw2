# DimASR research log

Frozen `jhu-clsp/mmBERT-small` (`cb354c22829c363bc11a8fbd6dca095259b87b31`). Each row is the concatenation of the CLS state and the mean of the aspect tokens, plus a learned dataset embedding. Valence and arousal are mapped with `1 + 8 sigmoid`. The selection metric is the official macro VA RMSE on the development split. Test labels are never read. CodaBench scores are not used for selection.

## Completed H1–H5 benchmark

One shared cache, three seeds (42, 123, 2026), 30 epochs, patience 5, batch 128, head learning rate `3e-4`, LogSigma learning rate `1e-3`. Development macro RMSE, mean and sample standard deviation across seeds:

| Head | Idea | Parameters | Dev macro RMSE |
|---|---|---:|---:|
| H1 | Separate valence and arousal residual trunks | 677,186 | 1.4567 ± 0.0099 |
| H2 | One private branch per language | 719,180 | 1.5251 ± 0.0107 |
| H3 | Shared trunk plus a zero-initialized language residual | 673,870 | 1.4945 ± 0.0137 |
| H4 | H2 branches mixed by a row-stochastic matrix | 719,216 | 1.5168 ± 0.0098 |
| H5 | Dense two-gate mixture of two shared and six language experts | 609,618 | 1.4596 ± 0.0083 |

H1 is the best frozen head on development. H5 is next and is the architecture used in the ablations below, because the question is whether the loss, the uncertainty weights, the parallel penalty, the residual corrector or an inference-time translation changes that head. The five submission archives in `runs/mmbert_full_20261128T085710_016755/submissions/` average the three seeds of each head. They have not been scored on CodaBench.

## Ablation protocol

Every new experiment trains only H5 on the same frozen cache. Seeds are 42 and 123. The remaining schedule matches the benchmark: 30 epochs, patience 5, batch 128, head learning rate `3e-4`, LogSigma learning rate `1e-3`, AdamW, 5% warmup, gradient clip 1.0, and the square-root dataset sampler. `synthetic` and `smoke` shorten the budget and do not write a competition ZIP. `full` writes one ZIP per configuration and seed.

The experiments are independent. CCC, cross-lingual consistency, translation and a non-global LogSigma are not combined. There is no seed ensemble, no architecture ensemble, no encoder fine-tuning and no mmBERT-base run in this stage.

For every trained configuration the report stores official-contract macro RMSE, per-dataset RMSE, valence and arousal RMSE, Pearson correlation, concordance correlation, signed bias, gold and predicted means and standard deviations, and the ratio of predicted to gold standard deviation. Across two seeds the table stores the mean and the sample standard deviation.

Train, development and test features are cached before mmBERT-small is released. A later run reuses that cache, and a finished H5 checkpoint, when the data fingerprint, seed and objective match. Submission archives are written only in `full` mode, one per configuration and seed, and each archive is checked for ten datasets, 9658 records and 16186 aspects. Test labels are never used for training, calibration or model selection. The official evaluator parity check is `tests/test_training.py`.

These ablation runs have not been launched at full scale. The numbers above are the earlier H1–H5 benchmark, not these five experiments.

### 1. Loss

`notebooks/04_loss_ablation.ipynb`. The supervised loss changes. The head and the data do not.

| Name | Objective |
|---|---|
| `mse` | Mean squared error, no uncertainty weights |
| `logsigma` | Original global LogSigma, the H5 baseline |
| `logsigma_ccc_v` | LogSigma + 0.1 (1 − CCC) on valence |
| `logsigma_ccc_a` | LogSigma + 0.1 (1 − CCC) on arousal |
| `logsigma_ccc_dual` | LogSigma + 0.1 (1 − CCC) on each axis |
| `logsigma_ccc_a_025` | LogSigma + 0.25 (1 − CCC) on arousal |

CCC is Lin's concordance, computed in FP32. A dataset contributes only when the minibatch has at least eight of its rows and the gold axis is not constant. The history records the penalty for each axis, how many dataset groups were valid, and how many were seen. The same seed keeps the sampler and the initial weights aligned across these variants: the concordance term does not draw random numbers.

### 2. CatBoost residual correction

`notebooks/05_catboost_correction.ipynb`. H5 is trained on all training rows and, separately, with grouped 5-fold out-of-fold predictions. The outer fold is not used for early stopping, so each fold runs the configured epoch budget rather than the 8-epoch schedule of the earlier exploratory OOF. The residual target is gold minus the raw prediction.

The comparison is raw output, shrunk dataset-mean bias, ridge, random forest, and CatBoost. CatBoost is crossed by feature set and weight:

- CB1: raw valence and arousal, plus language, dataset and domain.
- CB2: CB1 plus lengths, token counts, fragmentation, punctuation, aspect repetition and truncation.
- Natural weights, or dataset-balanced weights. Those weights give every dataset the same total mass and are then scaled so their mean is 1. The same weights are used on the CatBoost training rows and on its inner validation rows.

The neural out-of-fold run uses the same H5 objective and the same epoch budget as the final head. It does not read the outer fold's labels for early stopping. About 20% of the out-of-fold rows, in whole connected groups, choose eta from {0, 0.25, 0.5, 0.75, 1}. A group stays intact, so a sentence, a duplicate text and a parallel RU/UK/TT record are not split. CatBoost chooses its tree count on a second grouped split of the fitting rows only (depth 4, learning rate 0.03, L2 10, at most 500 iterations, patience 50). Eta 0 keeps the raw neural prediction. Every fitted variant is then applied to development and test. The saved artifacts are the model, the preprocessing, the selected tree count, the feature schema and eta. `full` writes one ZIP per variant and seed. Synthetic and smoke do not.

### 3. LogSigma grouping

`notebooks/06_logsigma_ablation.ipynb`. H5 is unchanged. Only the uncertainty parameters change.

| Grouping | Trainable log-variances |
|---|---:|
| Global | 2 |
| Language | 12 (six languages, two axes) |
| Dataset | 20 (ten datasets, two axes) |

Parameters start at zero and are not weight-decayed. The loss sums the two axes and then averages over examples, so a grouped model whose rows share one pair matches global LogSigma, including the gradient with respect to the prediction. The saved report names each language or dataset and stores its valence and arousal log-variance together with the loss weight `exp(−s)`.

### 4. Cross-lingual consistency

`notebooks/07_consistency.ipynb`. The baseline is global LogSigma. The alternative adds λ = 0.1 times the mean pairwise squared difference of predictions on structurally verified Russian, Ukrainian and Tatar training triples. Both runs use the same supervised sampler and initialization. λ = 0 still reads the triples, but it does not backpropagate the penalty, so a zero penalty cannot become an AdamW update. The report gives squared and absolute disagreement for RU–UK, RU–TT and UK–TT, separately for valence and arousal, on the training triples and on development rows aligned by record id. A smaller divergence without a better development score is not treated as an improvement.

### 5. Frozen translation

`notebooks/08_frozen_translation.ipynb`. H5 is trained on the original sentences. At inference a frozen `facebook/nllb-200-distilled-600M`, revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, translates Tatar to Russian, Ukrainian to Russian, and Russian to English. Both the sentence and the aspect are translated. The head then sees the target language and the target dataset (`tat_restaurant` and `ukr_restaurant` become `rus_restaurant`; `rus_restaurant` becomes `eng_restaurant`). Scores and submissions keep the original row id, dataset and aspect. If either translation is empty or implausibly long, the original sentence and aspect are used. Translations and translated features are computed once, before the seed and fusion loops, and the revision is stored with the cache. The training set is not augmented, and the translator is not fine-tuned.

The development comparison, for each seed, is:

- native predictions;
- predictions on the translated sentence and aspect;
- the equal average of the two predictions;
- valence replaced by the equal average, with arousal left native.

`synthetic` uses a deterministic stand-in. `smoke` and `full` load the pinned NLLB checkpoint. A separate smoke test checks that the real model translates a short sentence and its aspect.
