# Reduced benchmark plan (adopted 2026-12-17 22:15; the full 25/33-sample plan is future work)
Full training benchmark stopped gracefully via outputs/STOP after 16 completed runs (S1 x6, S2 x6, S3 x4) and
4 partial checkpoints (S3 random s0/s1, S4 autopilot s0/s1), all kept.
Training subset (7): S1 S2 S3 S21 S11 S12 S10 - regimes: sparse baseline, unimodal MW with good prior,
multimodal MW, multimodal with thin mode, dense MW, thin SW/DW bundles, sparsest thin.
Eval subset (6): S12 S18 S13 S22 S8 S24 - evenly spaced catalyst-size ranks (reactor log only; no truth used).
Runs per sample: autopilot seeds 0,1; random seed 0; fixed; greedy. Budget 60 s. Workers 2.
Supplementary (kept, not in the main table): random seed 1 on S1, S2.
Eval run (reduced held-out): samples S24 S18 S22 S8 S12 S13; autopilot s0 + fixed; frozen config
