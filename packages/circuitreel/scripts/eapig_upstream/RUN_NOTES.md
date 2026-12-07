# Run Notes — `scripts/eapig_upstream`

Frozen plan: [PLAN.md](PLAN.md) at commit `f37e4b6` (not modified after freeze).
Pinned upstream: `hannamw/EAP-IG@e24bafd3d22af2c59ac5a83e0a6581b89b5c05dd` on `transformer-lens==3.9.0`.

## Pre-rental patch review notes (`@antelope` P1–P4 on `acfcdd0`)

1. **P1 + P2a (`eapig_upstream.patch`, `P-2M-ACT` CPU offload):**
   - Replaced the invalid `activations_*.detach().to('cpu', pin_memory=True)` calls in `src/eap/attribute.py:get_scores_ig_activations` with unconditional `activations_* = activations_*.detach().cpu()` followed by `if _*_on_cuda: activations_* = activations_*.pin_memory(); torch.cuda.empty_cache()`.
   - This makes the offload statements execute during CPU parity tests and avoids a `TypeError` on CUDA.
   - Updated patch SHA-256: `0175215031f4508f885cb35baaec1d6de736c757decb4ea1e8a48d49b1ed88f3` (recorded in `eapig_upstream.patch.sha256`).
2. **P2b (`run_g0.py`, `G0.0` shortest-row GPU smoke test):**
   - Added `G0.0` as the very first GPU step in `run_g0.py` (before `G0.1`): runs the `corrupted_fn` CPU→GPU swap + restore and all four patched paths (`P-2M-EAP`, `P-2M-ACT` at `ig_steps=1`, `P-2M-NODE`, and `P-2M-EVAL` `evaluate_graph` + `evaluate_baseline`) under `bf16` autocast on the single shortest unframed row of the first loaded adapter, asserting finite outputs and exact EM weight restoration before any longer G0 loop executes.
3. **P3 (`pre_rental_parity_log.txt`):**
   - Committed the full `pytest -v` output run with `EAPIG_UPSTREAM_DIR` set (`5 passed, 0 skipped`) together with exact `torch` (`2.15.0`), `transformer-lens` (`3.9.0`), `transformers` (`5.27.0`), `peft` (`0.22.0`), upstream commit SHA, and patch SHA-256.
4. **P4 (Documented deviation of `P-2M-ACT` from frozen `PLAN.md` §4.5 text):**
   - In frozen `PLAN.md` §4.5, `P-2M-ACT` is described as computing `activation_difference` after both forward passes and then offloading `activations_corrupted` / `activations_clean` to CPU.
   - In `eapig_upstream.patch` (`src/eap/attribute.py:get_scores_ig_activations`), `activations_corrupted` is accumulated into `activation_difference` (`+= activations_corrupted`) and offloaded to CPU *before* `activations_clean` is allocated/cached, after which `activation_difference -= activations_clean` runs and `means` (for `mean` interventions) is added after the subtraction.
   - **Reason:** Keeps at most two activation-sized GPU buffers (`activation_difference` + one of `activations_corrupted` / `activations_clean`) resident simultaneously rather than three, avoiding >141 GB VRAM OOM on 14B `float32`.
   - **Equivalence:** For `intervention='patching'` (the sole intervention used across every arm of this study), `0 + corrupted - clean` is bit-for-bit identical to unpatched `e24bafd`, verified to `0.0` max abs diff (`torch.equal`) in `tests/test_eapig_upstream_patches.py::test_zero_diff_all_four_patches_corrupted_fn_none`. For `mean` interventions (unused here), the floating-point addition order differs. Frozen `PLAN.md` (`f37e4b6`) is intentionally left untouched.

## Amendment 1 pre-Main notes (`@antelope` C1)

5. **C1 (`grad_row_pool_10` ranking rule & pre-judging spec hash):**
   - Per `@windflower`'s C1(a) choice, `grad_row_pool_10` ranks Mapping B pieces by unsigned `|s_rem(p)|` (matching Stage 1B `one_shot_all_10`'s unsigned ranking rule), with the signed `s_rem(p)` edit set and overlap logged descriptively alongside.
   - `grad_row_pool_10` is scored inside Worker 0's spec phase (`run_main.py`), and its edit set (`specs["grad_row_pool_10"]`) is included in the combined `eapig_upstream_specs.json` and hashed in `eapig_upstream_specs.json.sha256`, committed **before any judge API call** (`PLAN.md` §7.1).
