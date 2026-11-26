# Fixture run directories

Four run directories written by circuitreel itself on 2026-11-26 (a Linux VM, CPU): a 60-step LoRA fine-tune of
`HuggingFaceTB/SmolLM2-135M-Instruct` on 108 synthetic one-line film reviews, with `circuitreel.watch`.

| Directory | Recorded with | Kind |
|---|---|---|
| `spool-old` | circuitreel `main` at `10dd74a` | circuitreel's own snapshots |
| `ckpt-old` | the same | the Trainer's checkpoints (`save_steps=10`) |
| `spool-new` | branch `feat/manifest-identity-live` at `725f951`, with `CIRCUITREEL_RENTAL=lambda:0a1b2c` | circuitreel's own snapshots; then `circuitreel probe` |
| `ckpt-new` | the same branch, no rental | the Trainer's checkpoints |

`running-run.json` is the record as it was partway through that probe. The branch at `725f951` wrote it to
`run.json`; circuitreel as merged (`0ca4099`) writes a running probe's record to `run.live.json`, which is where
the test puts it.

Left out: every weight file (`*.safetensors`, `adapter/`), `dashboard.html` and `answers.json`. The Trainer's own
output folders are not here, so `checkpoint_dir` in the two `weights.json` files points at a path that does not
exist. `first_batch.json` and `dataset_scan.json` hold the synthetic reviews as token ids; no tokenizer was at hand to
decode them when the runs were recorded, so they hold no text.
