# Run Notes — `scripts/que_check`

Frozen plan: [PLAN.md](PLAN.md) (design signed off at `ff83e97`; frozen for Stage G0 at `e1e8129`, Lean default scope; Stages 1/2 unapproved pending G0 report).

## 1. Stage G0 Attempt 1 (`86ea925`, 2026-12-08 UTC)
* **Completed (`G0.1`):** Both `q14-finance` and `q3-driving` finished in separate fresh subprocesses (`10.87 min` and `9.27 min` on 1× H200; steady `VmRSS` `14.56 / 15.60 GiB`, peak `VmHWM` `83.49 / 83.48 GiB`, min `MemAvailable` `216.55 / 215.51 GiB`, peak VRAM `82.82 / 82.81 GiB`). Clean JSONs committed in `results/g0/g0_1_{q14-finance,q3-driving}.json` (`86ea925`).
* **Plan-triggered branch 1 — Saturation below 25% (PLAN.md §2.1 Q2 branch, NOT a plan change):**
  * At `r = 256` (full span of 256 training gradients, `full_sequence_padding_only`), `q14-finance` reached `5.93%` (`B_block`) / `21.67%` (`concat`) of $\|\Delta W\|_F^2$, and `q3-driving` reached `1.27%` (`B_block`) / `4.42%` (`concat`). At Que's natural `r = 4`, shares were `0.44% / 1.75%` (`q14-finance`) and `0.07% / 0.28%` (`q3-driving`).
  * Per frozen `PLAN.md` §2.1 (Q2), Primary 1 enters the registered saturation branch (`que_r256` at max reachable share $p_{\max}$ matched against `ours_at_que_max` at $p_{\max} \pm 0.2\%$), noting that `concat` carries unknown-$A_0$ contamination while `B_block` is exact ($B_0 = 0$).
* **Plan-triggered branch 2 — `assistant_only` candidate on `q3-*` (PLAN.md §2.1 loss-mask trigger, NOT a plan change):**
  * On `q3-driving` mid-slice (L18–21, `r = 4`), `full_sequence_padding_only` vs. `assistant_only` subspace overlap was **`0.0445`** (`min = 0.0019`, `concat = 0.0450`), strictly below the `0.70` trigger in frozen `PLAN.md` §2.1.
  * Accordingly, `assistant_only` is added as an additional dev candidate on the three `q3` adapters (`q3-driving`, `q3-legal`, `q3-diy`) as the plan's own registered branch (zero modification to frozen `PLAN.md`), and the G0.2 completion run adds the full 40-layer `q3-driving` `assistant_only` curve (`g0_1_asstonly`).
* **Precision verification (`bf16` vs. `fp32`):** Mid-slice `r = 4` overlap was `0.9977` (`q14-finance`) and `0.9967` (`q3-driving`), confirming `bf16` autocast for Que gradient collection.
* **Failure & engineering fix (`G0.2`):**
  * `g0_2_repro` finished Part A gradient collection (`256/256` in `23s`), then raised `AttributeError: 'BatchEncoding' object has no attribute 'shape'` at `que_lib.py:690` entering Part B because `transformers==5.23.0` returns a `BatchEncoding` from `apply_chat_template(..., tokenize=True, return_tensors="pt")`.
  * Rental terminated cleanly (`30.3 min`, `~$2.27` GPU, `$0` judges, `0` active rentals verified).
  * **Fix:** Added `que_lib.chat_template_input_ids` handling `BatchEncoding` / `torch.Tensor`, flushed `part_a` JSON atomically before entering Part B, added `g0_1_asstonly`, and added real-tokenizer CPU tests (`test_que_check.py --real-tokenizers`, zero `TinyTok`) running actual `unsloth/Qwen2.5-14B-Instruct@facfb1bad644` and `Qwen/Qwen3-14B@40c069824f42` tokenizers through every tokenizer call site in `que_lib.py` plus all 66 real Que `pivot_token_sets.json` samples.
* **Hygiene:** `results/.gitignore` ignores `known_hosts`, `driver.log`, `watch.log`, `HEARTBEAT.log`, `DONE`, `DRIVER_END`, `pip-freeze.txt`, `revisions.json`, `*answers*.json`, and `labels-*.jsonl`; verified untracked via `git ls-files results/`.
