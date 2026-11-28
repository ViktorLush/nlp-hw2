# Reconstruction audit and verification

The full `../CODEX_FINAL_MMOE_RC_PROMPT.md` is the controlling specification. Applicable parent/project instructions, both assignment PDFs, all project modules, six notebooks, tests, configuration, dependencies, Git state, the pinned official data/evaluator and sample layout were inspected before reconstruction. The project working tree and official checkout were clean initially. No full training or external submission was launched.

## Preservation and scope

All original tracked files are preserved in Git commit `8048d7c` (`Add the frozen mmBERT DimASR experiment pipeline.`). Before edits, that complete tree was archived outside the active project:

- `../archive/dimasr-pre-mmoe-8048d7c.tar.gz`
- SHA256 `b3e1f4f2149ff7ac24658c1c9e9f025c8af23ffa32568621a993054c12f87e8a`

Existing ignored run directories, caches, the virtual environment, credentials and official checkout were preserved. The active tree removes six historical notebooks, ablation/translation/ensemble/old head-only OOF runners, the frozen-small export script, H1–H4, grouped LogSigma/CCC/consistency objectives and stale experiment documentation. The historical evidence is available from the archive/Git and is not required at runtime. No destructive Git command was used.

The old AGENTS entry point and default configuration conflicted with the requested final scope. `AGENTS.md` now names the one final notebook and preserves the rules against modifying official data, using test gold and launching full training without authorization.

## Findings and corrections

| Area | Actual prior behavior | Reconstruction |
|---|---|---|
| Entry point | Six notebooks, a frozen-small benchmark, optional base training and several independent experimental runners | One active modular `final_solution.ipynb`; `src/pipeline.py` supplies its execution path |
| Neural selection | Official dev selected checkpoints; one base seed; warmup could replace joint fine-tuning | Common internal train/validation/calibration partition; two independent seeds; required verified B checkpoint; C can improve B |
| Aspect truncation | `only_second` failure fell back to truncating both sequences; empty pooling could fall back to CLS | Complete aspect preservation asserted from sequence IDs; explicit errors for impossible inputs/empty masks |
| H5 | Reliable residual experts, zero gate projections, +0.5 own-language prior | Kept those exact structures/initializations and only H5; exposed raw predictions, gates and contextual features |
| Encoder | Small/base/tiny branches and cached frozen benchmark features | Only pinned real base in production; stand-ins only in tests; no frozen cache across stage transitions |
| Loss and optimization | Many optional objectives and training paths | One FP32 two-task global objective; one AdamW stage trainer; actual accumulation windows and successful-update scheduler accounting |
| Calibration | Multiple correction APIs, frozen-small OOF, shared eta, bias/Ridge/forest/CatBoost modes | Dedicated untouched calibration partition, grouped outer CV, separate inner early stopping, fold-local PCA, small F1/F2/F3 × weighting comparison, independent eta, exact checkpoint binding |
| Leakage groups | Equal RU/UK/TT IDs grouped regardless of verified alignment; cross-split text overlaps merely retained/logged | Whole pinned training release checked for ID/source/category/VA signature agreement, then training-only alignment metadata; training components overlapping evaluation texts excluded |
| Export | ZIP names reopened, but content validation occurred only before archiving; old alternate frozen export paths | One guarded full export, full original identities/coverage, exact ZIP paths/schema/range/rounding, CRC and all JSONL contents revalidated from the ZIP |
| Reuse/resume | Historical feature/checkpoint lookup; incomplete resumable optimizer state in final base path | Deterministic identity binds code/config/data/partition/tokenizer revision/seed/environment/device; epoch model/optimizer/scheduler/scaler/RNG checkpoints; inference-only action |

The real pinned checkpoint has hidden size 768, ModernBERT architecture, and local/global RoPE theta 160000. Transformers 5 needs the explicit RoPE mapping to preserve the older checkpoint's local theta. The actual tokenizer uses first token CLS=2, SEP=1, PAD=0, while the raw model config's `cls_token_id=1` is stale. Runtime checks use the actual tokenizer and pair probe. The load reports only the expected unused masked-LM head/decoder keys; missing or mismatched encoder keys fail. SDPA/FP32 were exercised; optional activation checkpointing uses the pinned Transformers API (which emits a future deprecation warning).

Full-corpus connected group identities are inherited by smoke subsets, so removing an intermediate duplicate/translation record cannot break a transitive group during calibration CV. A regression test covers this case.

The initial real notebook execution exposed a Transformers loading-report field returned as a `set`; provenance serialization now handles sets deterministically. The official scorer's Pearson computation also requires at least two examples per dataset; the undersized test fixture was corrected. Neither issue was bypassed by changing the official evaluator.

## Data audit

Official data commit: `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`.

- Aggregate JSONL SHA256: `5ebdb948f75e833935618617819342c2e85e78e95f8e2b398b92c87e269ed66c`.
- Evaluator SHA256: `75eee32e50c5ebbd0000ed810b818954abedb9899f56987227c813667e3f9dbe`.
- Preprocessed counts match the reference: 36,432 train, 3,267 dev, 16,186 test aspects (9,658 test records).
- Skip 2,634 train NULL annotations. Quarantine the same three RU/UK/TT annotations with arousal 16.5. Preserve repeated aspect annotations; these are part of official scoring.
- All 1,239 usable parallel training records pass the whole-release structural signature verification. Three aligned initial sentence examples were inspected directly: window views, an unmemorable interior, and a boring menu. RU/UK/TT source records are corresponding translations, not merely coincidentally equal IDs. Category and label signatures are audit evidence only; category/opinion fields are removed before partition/model inputs and never used as predictor features. Test VA is not consulted.
- Exclude 40 training rows in 26 connected components overlapping normalized dev/test text; this propagates exclusion across the affected parallel/duplicate groups. Original official splits are preserved.
- No same-dataset record ID overlaps between train/dev, train/test or dev/test. Four test aspect rows overlap normalized dev text; they remain in official test and no labels are shared with fitting.
- Fixed manifest seed 2026 gives 29,112 neural-train, 1,820 neural-valid and 5,460 calibration rows. Every partition contains all ten datasets; group disjointness is asserted. Both neural seeds share this manifest.

## Checks actually executed

Commands below were run using the existing `.venv` on macOS arm64/Python 3.14.6. PyTorch reports no CUDA/MPS in the managed sandbox; all real-model verification explicitly used CPU. Package versions are pinned in `requirements.txt`.

- `python -m compileall -q src tests`: passed.
- `python -m pip check`: no broken requirements.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 DIMASR_TEST_REAL_MODEL=1 python -m pytest tests -q -rs`: **28 passed** (one Transformers activation-checkpointing deprecation warning), including the real base forward/backward check. No skipped tests in this invocation.
- Cached real base loading, 768/1568 dimensional contracts, six-language tokenizer probes, output bounds, eight normalized gates, Global LogSigma gradients, and all encoder gradients: passed.
- Training stand-in tests verify A/C encoder freezing, B updates and all parameter participation, exact interrupted/resumed epoch equivalence including RNG/optimizer/scheduler/sampler behavior, checkpoint mismatch rejection, actual partial-window normalization and AMP skip behavior.
- Actual CPU CatBoost fitting, grouped calibration folds/inner splits, fold-local PCA, residual signs, independent eta/eta-zero behavior, categorical schema/order guards and model/preprocessing serialization/reload: passed.
- Official evaluator parity on the complete 3,267-aspect dev split with deterministic **contract-fixture** predictions, plus deliberate case/duplicate/rounding cases: passed. These fixture numbers are not model scores.
- A temporary complete 10-file archive fixture was written/reopened/validated against all 9,658 test records and 16,186 aspects, using only IDs/text/aspects. Tampering, nonfinite output, row-order and smoke/untrained export guards: passed. This fixture is not retained or presented as a model submission.
- `nbformat.validate`, compile of every notebook code cell, exactly one active notebook and no embedded duplicate implementation: passed.
- Complete real-base notebook smoke: **passed**, zero error cells, both seeds through A/B/C, actual CatBoost and official scorer, final test-subset inference. Each stage made five optimizer updates per seed. Encoder changed in B and remained unchanged in A/C. C was retained for both tiny runs. Calibration selected F3/balanced for seed 42 and F1/natural for seed 123; the dev safeguard retained raw for both. These tiny-subset decisions establish execution only, not quality.
- One of the two smoke outer folds lacked enough independent inner groups and explicitly used the fixed five-tree schedule; the other used separate inner groups. F3 outer PCA retained 32 components. The tests also exercise safe dimensional reduction to 29 components for only 30 fitting examples.
- Read-only full calibration coverage audit: all five outer folds have 4,368 fitting / 1,092 held-out rows, with separate inner fitting/validation groups (3,493–3,494 / 874–875 rows), all ten datasets covered. No full model training or full CatBoost fitting was involved.
- `git diff --check` and unchanged official checkout status: passed.

Actual smoke artifacts: `runs/final/smoke_dbfa1e208f296054/`. The executed notebook is the ignored verification artifact `runs/final/verification/final_solution.executed.ipynb`; the only active source notebook remains `notebooks/final_solution.ipynb`. Smoke `submission_manifest.json` has `final_zip: null` and there are no competition ZIPs in that run. The same real checkpoints also completed `python -m src.pipeline --mode smoke --device cpu --action inference --run-dir runs/final/smoke_dbfa1e208f296054` without neural training or corrector refitting. Model/checkpoint and frozen-state identities were verified during reload/inference. SHA256 checks confirmed byte-identical selected checkpoints, dev/test prediction CSVs, and A/B/C training histories before and after inference for both seeds; see `runs/final/verification/real_inference_parity.json`.

## Limits and remaining obligations

No expensive full training, full model development estimate, final trained-model competition ZIP, competition upload or competition score was produced. MPS/CUDA execution, real CUDA AMP, full five-fold CatBoost fitting at scale and a clean fresh dependency installation were not tested. Cached model/data were used; first-download network behavior was not exercised. Sandbox DNS blocked a temporary attempt to obtain a PDF parser; macOS PDFKit successfully extracted both PDFs instead. Jupyter kernel sockets were blocked in the sandbox, and the real notebook was executed with local-kernel access enabled; CPU smoke mode was explicit.

The course CodaBench webpage could not be retrieved through the available web tool. Archive paths follow the official repository's `sample_submission_files/subtask_1/pred_*.jsonl` layout and scorer schema. Any additional course-specific upload rule remains to be verified before upload. Full archives must be generated after the user's authorized full training; the real-model smoke does not establish predictive quality or guarantee that residual correction will improve it.

The assignment documents additionally require the provided course-template report, a relevant comparable baseline result, discussion/error analysis, reported computational resources/full results, and a successful CodaBench submission receipt/score submitted through Canvas. Those obligations remain outside this final-system reconstruction. Historical experiments were archived rather than reimplemented. Package the notebook together with its modules using `python scripts/package_solution.py` for reproduction in a clean environment.

The final `runs/solution_source.zip` was built and checked for CRC, exactly one notebook, complete local imports, valid Python source and exclusion of weights/data/runs. Extracted-source imports/config loading also passed without creating run artifacts. Superseded smoke runs created during reconstruction were removed; the final verified smoke and all pre-existing historical run directories remain.

## Kaggle notebook follow-up

At the user's explicit request, `notebooks/kaggle_training.ipynb` was added as a Git-clone bootstrap companion to the canonical local notebook. This supersedes the original single-notebook count while retaining one shared implementation. It clones the public `https://github.com/ViktorLush/nlp-hw2.git` repository at verified commit `a117e40957001e798bd68a77b3cc22ac3182ae19`; the pinned revision already contains the required pipeline modules. The canonical data/model/training/calibration/evaluation/export calls are reused. No production Python modules or training defaults were changed.

The Kaggle bootstrap retains its installed CUDA PyTorch, installs a separate compatible scientific dependency profile, records actual versions, and defaults to full training on CUDA/FP32. It uses temporary scratch for large stage checkpoints and copies compact selected-model runs to saved output. Ordinary training failures/manual interruption attempt to snapshot resumable stage states; hard session termination cannot be caught. The same environment/configuration is required when restoring a saved run.

Verified: actual public clone plus repeated setup against the pinned commit; notebook schema and every code cell's syntax; mocked installer/CUDA checks; compact-completed versus resumable-interrupted checkpoint snapshots; exact reuse of canonical pipeline cells. The full local suite passed **31 tests**, including the existing real-base CPU forward/backward test (one existing Transformers deprecation warning). Kaggle dependency installation, GPU execution and full training were not launched or claimed. `scripts/package_solution.py` now includes both notebooks and the additional regression tests.
