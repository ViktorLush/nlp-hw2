# Final DimASR MMoE-RC

`CODEX_FINAL_MMOE_RC_PROMPT.md` in the parent directory was the reconstruction specification. The sole active notebook is `notebooks/final_solution.ipynb`; implementation lives in `src/`, configuration in `configs/final.yaml`.

Do not modify the official sibling `../DimABSA2026`, pinned at `bdc93be1224106ae7d3eb95739c02a76ed4ae8a1`. Test VA must never be parsed into modeling objects or used for selection. Keep the three internal train partitions and both seeds disjoint as specified. No ensemble or frozen-small runtime paths.

Do not start full training unless explicitly requested. Smoke uses real mmBERT-base on small subsets and must not emit competition archives. Test doubles live only under `tests/`. Keep the notebook modular. Old research evidence lives in Git commit `8048d7c` and the documented pre-reconstruction archive; existing ignored runs are unrelated and must not be reused.
