One-off scripts used to establish the numbers in the top-level README. Kept so
the measurements can be reproduced or challenged, not because anything depends
on them.

* `ab_silence.sh` — silence capping on vs off, same 150 calls each way
* `ab_cpu.sh` — how many preparation workers a box should run
* `ab2.sh`, `ab_rp.sh` — repetition penalty 1.00 vs 1.05
* `run_conc_sweep.sh` — the concurrency ladder behind the per-GPU rates
* `wait_and_smoke.sh` — first-boot smoke test, superseded by bootstrap.sh
