# Historical source status

This directory preserves the available research sources and result snapshots. It is evidence and background, not the package's portable run directory. Use the scripts in `src/` for current final-method reproduction.

The original documents can contain superseded protocols, absolute paths, outdated “not submitted” statements, and inconsistent terminology. The following current facts take precedence:

- The final annotated blend uses 622 labels identified by the team as human annotations. An older report's claim of a matching proxy-run merged file was not verified, and the team explicitly says it could not verify it. Do not cite that claim as established provenance.
- The actual final manual blend is byte-identical under `pred_test_manual_blend.csv` and `pred_test_v3_manual_blend.csv`. It is not an explicit fusion with the label-free v3 output.
- The best recorded target results are .63 V for that blend and .69 A for Ashot's identity experts, in separate files. Ashot tanh A scored .66. These two new scores postdate the original integration report.
- Some exploratory probes and the historical two-feature OLS did train on proxy. Those are not the final annotated-head or feature-taught expert fitting routes.
- Final comparative evaluation is CCC on the rescaled mock with prescribed prediction moments. The old raw-label/estimated-scale protocols are historical only.
- Ashot's saved per-expert output normalization uses fit moments in the implementation/state. Ref diagnostics are separate.
- Ashot's full `schema.py`, `research_next.py`, original benchmark cache and notebooks 02/03 were absent. Frozen predictions and the deployed 08 bundle were present. The narrow `src/research_next.py` compatibility class and reconstructed `src/train_ashot.py` do not pretend to be missing original research code.

Descriptions and evidence in `docs/` identify which methods actually produced the final files. Archived API annotation scripts are not called by any package entry point. The source archive contains no API credentials, SSH keys or local account configuration.
