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

## Post-G0-R Attempt 1 host-memory fix & budget table (no plan change; `AMENDMENT_1.md` `50adb5e` untouched)

6. **Root cause of `G0-R` Attempt 1 `rc=137` (`ca55f1e`) and exact engineering fix:**
   - **What failed:** Pinning both full `~49.2 GiB` CPU snapshots (`w_base_cpu` + `w_em_cpu`) via `pin_memory()` pushed `q3-legal` to `VmRSS = 156.9 GiB`, **`VmHWM = 203.6 GiB`** (vs. unpinned Attempt 2: `109.6 / 164.5 GiB`), retained `q3-legal`'s freed pinned blocks inside PyTorch's `CachingHostAllocator` across adapters (`MemAvailable = 56.2 GiB` entering `q3-diy`), and triggered Linux OOM (`rc=137`) during `q3-diy`'s `HookedTransformer` conversion on the `235 GiB` VM.
   - **Why we chose unpinned snapshots + one `0.33 GiB` (`356.5 MB`) pinned staging buffer (`eapig_lib.py:make_two_model_corrupted_fn`):** Keeps `w_base_cpu` and `w_em_cpu` 100% unpinned (eliminating `~106 GiB` of locked host memory and `CachingHostAllocator` bloat — `320×` less pinned RAM), while copying each tensor (`<= 356.5 MB`) into a single reusable pinned staging tensor before synchronous pinned H2D DMA (`~2.5–3.5s` round-trip vs. `1.924s` full-pinned and `~8–12s` raw unpinned). Both `run_g0.py` and `run_main.py` share this exact swapper.
   - **One fresh OS subprocess per adapter in `run_g0.sh` (`--adapter {q3-legal,q3-diy,q3-driving}`, REQUIRED when `--two-model-only`):** Matches `run_main.py`'s exact per-adapter process lifecycle so the OS kernel reclaims 100% of host RAM, glibc arenas, and allocator pools between adapters (`MemAvailable` resets to `~230 GiB` before every adapter). Passing `--two-model-only --adapter all` is rejected with `rc=2`.
   - **Unused graphs skipped & freed:** In `--two-model-only` (and `run_main.py` when `PROMPT_PAIR=none`), unused `g_unp_edge` / `g_unp_node` are never built; in `G0-R`, `q3-diy` builds no graphs at all, and graphs + adapter objects are freed before exit.
   - **Per-stage A7 `200 / 220 GiB` self-stop + pre-load `MemAvailable` self-stop (`run_g0.py:rec_mem` & `check_mem_available`):** Every `rec_mem()` call in `--two-model-only` evaluates A7 (`VmHWM < 200 GiB` = pass, `200–220 GiB` = `warn_stop`, `>= 220 GiB` = `fail`) and exits cleanly (`rc=2`, saving `g0_report.json`) if `VmHWM >= 200 GiB`. Additionally, `check_mem_available` logs `/proc/meminfo` `MemAvailable` before every model load and exits cleanly (`rc=2`, saving `g0_report.json`) if below budget (`>= 105 GiB` before `base_cpu`, `>= 130 GiB` before `peft_m`, `>= 75 GiB` before `HookedTransformer`), preventing `SIGKILL`.
   - **Local dry-run verification (`tests/test_eapig_upstream_patches.py::test_staged_swap_and_host_memory_accounting`):** Verifies (1) exact bit-for-bit restoration through the single-staging-buffer `make_two_model_corrupted_fn` + `swap_roundtrip()`, (2) CLI enforcement that `--two-model-only` rejects `--adapter all`, and (3) exact Qwen3-14B byte accounting (`49.21 GiB` adapted tensors, `0.332 GiB` staging buffer, `34.61 GiB` `P-2M-ACT` buffers → `~164.8 GiB` peak load / `~149.6 GiB` peak steady, `~70 GiB` margin on `235 GiB` VM).

7. **Host-memory budget table per stage on the `235 GiB` `1× H200` VM (units: GiB, matching `/proc/self/status` `KiB / 1024^2`):**

| Stage (inside one fresh adapter subprocess) | Measured prior baseline (Attempt 2 unpinned `e05344d` / G0-R pinned `ca55f1e`) | Expected `VmRSS` / `VmHWM` after fix | Expected `MemAvailable` (of `235 GiB`) | Headroom vs. `235 GiB` VM (vs. `190 GiB` target / `200 GiB` A7 bar) | Pre-load `MemAvailable` self-stop bar |
|---|---|---:|---:|---:|---:|
| Subprocess start (after prior adapter exits) | — *(single-process G0-R had `56.2 GiB` avail entering `q3-diy`)* | `~0.5 / ~0.5 GiB` | `~230 GiB` | `~234 GiB` | `>= 105 GiB` before `base_cpu` |
| `after_base_cpu_load` | `56.0 / 83.5 GiB` (both runs) | `56.0 / 83.5 GiB` | `~176 GiB` | `151.5 GiB` (`+106.5 / +116.5`) | — |
| `after_w_base_snapshot_and_free` (unpinned) | `54.5 / 105.2 GiB` (Attempt 2) vs. `79.5 / 127.2 GiB` (pinned G0-R) | `54.5 / 105.2 GiB` | `~178 GiB` | `129.8 GiB` (`+84.8 / +94.8`) | `>= 130 GiB` before `peft_m` |
| `peft_m` → `merged_hf` (before `HT` conversion) | `~110 GiB` live (`w_base_cpu` 54 + `merged_hf` 56) | `~110 / ~115 GiB` | `~122 GiB` | `120.0 GiB` (`+75.0 / +85.0`) | `>= 75 GiB` before `HT` |
| **`after_ht_load_<org>` (PEAK STAGE)** | **`109.6 / 164.5 GiB`** (Attempt 2 unpinned `q3-legal`) vs. `156.9 / 203.6 GiB` (pinned G0-R) | **`~110 / ~165 GiB`** (`+0.33 GiB` pinned stage) | **`~122 GiB`** *(peak transient `~68 GiB` avail)* | **`~70 GiB`** (`+25 GiB` below `190`, `+35 GiB` below A7 `200`) | — |
| `g_pat_edge` + `g_pat_node` ONLY (`q3-legal` / `q3-driving`; none on `q3-diy`) | `126.6 / 164.5 GiB` (Attempt 2, 4 graphs) | `~115 / ~165 GiB` (2 graphs only) | `~117 GiB` | `~70 GiB` (`+25 / +35`) | — |
| `G0-R.5` `P-2M-ACT` `m=1` (`q3-driving` longest `n_pos=553`, `2 × 17.3 GiB` pinned act buffers) | Not reached in prior attempts | `~150 / ~165 GiB` | `~82 GiB` | `~70 GiB` (`+25 / +35`) | — |
| `run_main.py` Option 2A (`--skip-act-2model`, no `P-2M-ACT` buffers; Phase C frees Phase A first) | Matches single-adapter subprocess | `~115 / ~165 GiB` | `~117 GiB` | `~70 GiB` (`+25 / +35`) | — |

   - **All stages stay `<= 165 GiB` expected peak (`>= 25 GiB` below the `190 GiB` threshold, `>= 35 GiB` below A7's `200 GiB` bar, and `>= 70 GiB` below the `235 GiB` VM).** Note that `run_g0.py`'s budget projection also updates `prior_g0_usd` from `$2.90` to exact settled cumulative spend **`$4.34`** (`$3.06` prior G0 + `$1.28` G0-R Attempt 1, verified from balance `$59.53 -> $55.19`).

8. **Post-G0-R Attempt 2 (`results/g0_r2/`) GPU VRAM fix (`eapig_lib.py:block_checkpoint_context`):**
   - **What happened in G0-R Attempt 2 (`18.4 min`, `~$1.51`, `prior_g0_usd` updated to `$5.85`):** Host memory worked to the decimal (`VmHWM = 164.14 / 164.51 / 163.98 GiB`, `A7=pass`, `MemAvail = 230.3 GiB` between subprocesses; `swap_roundtrip_s = 3.284s`; `G0-R.0` PASS, `G0-R.1`/`G0-R.2` ran on all 3 adapters; note `q3-driving` `logit_max_abs_diff_fp32 = 1.0538e-4` vs. `< 1e-4` bar with `M_dev` exact to `3e-7`). However, `G0-R.4`'s first row (`n_pos = 259`) hit CUDA OOM (`138.87 / 139.80 GiB`, trying to allocate `202.00 MiB = [1, 259, 40, 5120] × 4 B`) inside `transformer_block.py:176` (`self.ln1(value_input)`) because `use_split_qkv_input=True` saves 40 layers of `3× [1, n_pos, 40, 5120]` `float32` RMSNorm intermediates (even under `bf16` autocast, since RMSNorm runs in `float32`).
   - **Fix (`EL.block_checkpoint_context(ht)` in `run_g0.py` and `run_main.py`):** Per-block `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` that suppresses ONLY EAP's `activation_hook` during backward recomputation (preserving all intervention forward hooks and all backward hooks identically). Zero patches to `hannamw/EAP-IG` or `transformer-lens`, zero precision change, `0.0 GiB` extra host RAM, reduces peak VRAM at `n_pos = 553` from `~190+ GiB` to **`~77 GiB`**, and verified **`0.0` bit-for-bit `torch.equal`** on `P-2M-EAP`, `P-2M-NODE`, and `P-2M-ACT` in `tests/test_eapig_upstream_patches.py::test_block_checkpoint_context_zero_diff`.
