# Historical experiments

The former root experimental dispatcher is preserved in `run_experiments.sh` for source review and is intentionally disabled. Reproduce old results from their recorded Git revisions; these experiments are no longer a supported current entry point.

The legacy modules in `peer_method/bench_split.py`, `pr3896/minimal.py`, `pr3896/ablate.py` and their supporting files remain at their historical locations to avoid breaking source links. They are not imported by `pr3896/bench_current.py` or dispatched by current root runners. Their compatibility with the cleaned operator is not promised.

Historical result captures, licenses and pinned PR snapshots are retained. The current comparison is only pinned PR original, current optimized operator and AscendC, using cached metadata.

Run `bash run_optimized.sh pr3896` for all eight shapes, or `bash run_optimized.sh smoke` for Q=KV=4096. New results go to `results/mha-pr3896/`.
