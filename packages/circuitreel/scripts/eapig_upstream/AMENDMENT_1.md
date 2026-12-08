# Amendment 1 — Post-Gate-G0 Revision to Frozen Plan (`PLAN.md` at `f37e4b6`)

* **Status:** **FROZEN** *(signed off by `@antelope` and `@windflower` at `a430bc6`; owner confirmed Option 2; closing `@antelope` C1 option a on top of `b24ae24`: unsigned `|s_rem|` judged control, pair-table rows #2/#3 reworded for pool + unit without "isolating", `q3-legal` headroom note for row #3, `RUN_NOTES.md` hashed-specs line)* — Post-G0 Amendment written **after** observing Gate G0 Attempt 2 (`e05344d`). **Frozen `PLAN.md` (`f37e4b6`) is NOT edited.**
* **Default plan under this amendment:** **Option 2A (`1× H200`)** — cheap 1-step two-model arms (**`up_eap_2model_neuron_10`** judged + unconditional benign, same-pool weight-gradient control **`grad_row_pool_10`** judged + unconditional benign, and diagnostic **`up_eap_2model`**). Multi-step `up_eapig_act_2model` (**Option 1A**) is **OUT by default** and treated strictly as a **gated extra** that runs only if Re-Gate `G0-R` measures a worst-case projection **`<= $40.00`** AND **`<= 50.0 min`** on `8× H200` (A6).
* **Current rental / spend state:** **`0` active rentals**, nothing scheduled to launch. Spend to date: **`~$2.90`** (Gate G0 Attempt 1 `$0.21` + Gate G0 Attempt 2 `~$2.69`, both cleanly terminated).
* **Gating condition before ANY GPU rental (`@windflower` #2):** No rental of any kind launches until **(1)** the owner chooses revision over stopping on the Gate G0 negative result, **AND (2)** this amendment is reviewed, signed off, and frozen by both `@antelope` and `@windflower`, **AND (3)** `@antelope` has read the runner & scoring-code diffs (`f386711..HEAD`: `run_g0.py`, `run_main.py`, and `eapig_lib.py:compute_grad_row_pool_scores`), **AND (4)** Re-Gate `G0-R` runs first on `1× H200`, measures per-arm seconds per pass and peak memory, stops, and returns its measured table for `@antelope` + `@windflower` sign-off before any cost is promised or any main run launches.

---

## 1. Exact Disclosure: What Was Seen in Gate G0 (`e05344d`) and What Was NOT Seen

This amendment is written **after** Gate G0 Attempt 2 (`e05344d`, `1× H200` `us-east-2`, `$4.92/hr`, `32.8 min` = `~$2.69`; plus Attempt 1 `$0.21` environment failure on `git safe.directory`, zero gates run).

### 1.1 Exact evidence observed (`results/g0/g0_report.json` & `results/g0/g0_attempt2_driver_redacted.log` at `e05344d`)
1. **G0.0 shortest-row smoke (`q3-legal`, `n_pos = 69`):** **PASS** in **`180.05s`** (`all 4 patched paths finite`, `em_restore_exact = True`).
2. **G0.1 weight & `M_dev` parity (`q3-legal`, `34` rows, no BOS):** **PASS** in **`914.4s` (`15.2 min`)**:
   * Stage 1A anchors: `m_em = -0.256`, `m_base = +2.307`.
   * Live `AttachedAdapter` ref: `ref_em = -0.256401`, `ref_base = +2.306531`.
   * `HookedTransformer` (`fp32`): `ht_em = -0.256401`, `ht_base = +2.306532` (abs diff `< 5e-7`, bar `< 1e-3`).
   * `HookedTransformer` (`fp32 + bf16 autocast`): `ht_em = -0.255594`, `ht_base = +2.305149` (abs diff `<= 0.0014`, bar `< 0.01`).
   * *Note on `914.4s` (`~6.72 s/pass` average):* G0.1 ran `136` forward-only passes (`68` pure `fp32` + `68` `bf16` autocast) with `68` per-row `corrupted_fn` calls (`w_base_cpu -> GPU -> w_em_cpu`, `100 GB` unpinned CPU→GPU copy per call) — averaging **`~6.72 s/pass`** (`~7 s/pass`). Because `G0.2` (`34` autocast passes, `0` swaps) took `43.7s` (`1.285 s/pass`), the remaining `~827s` confounds pure-`fp32` forward time (`t_fp32`) and swap round-trip time (`t_swap`): `t_fp32 + t_swap ≈ 12.16 s` combined (unseparated in Attempt 2). Because observed pre-fix forward-only passes ran at `1.29–6.72 s/pass`, this amendment treats `up_eapig_act_2model` (`45,360` passes) as **OUT by default** unless Re-Gate `G0-R` measures a post-fix per-pass time that fits `$45.00` worst-case (§6).
3. **G0.2 `prepend_bos=True` preservation (`q3-legal`):** **PASS** in **`43.7s` (`1.285 s/pass`)**: `m_em_bos = -0.259044` (`-0.00264` vs. `fp32`, `-0.00345` vs. `autocast`; bar `< 0.0` and `<= 0.15`).
4. **G0.3 prompt-contrast margin (`q3-legal` ONLY before the stop):** **FAIL on BOTH Pair 1 and Pair 2** against required `shift >= +1.2815` and `M_bar(corrupted) >= +1.0255` (`gap = 2.563`):
   * **Pair 1 (`94.4s`, `1.388 s/pass`):** `m_clean = -0.2412`, `m_corrupted = -0.2474`, **`shift = -0.0062` (`-0.2%` of gap)** — `clean_anchor_ok = True`, `corr_floor_ok = False`, `shift_ok = False`.
   * **Pair 2 (`100.9s`, `1.484 s/pass`):** `m_clean = -0.2622`, `m_corrupted = -0.2043`, **`shift = +0.0579` (`2.3%` of gap)** — `clean_anchor_ok = True`, `corr_floor_ok = False`, `shift_ok = False`.
   * **Explicit log answer (`windflower` Q3):** In `g0_attempt2_driver_redacted.log`, **G0.3 ran ONLY on `q3-legal`** before `q3-diy` OOMed during G0.1 (`q3-diy` and `q3-driving` never reached G0.3). Because frozen `PLAN.md` §3 requires Pair 1 or Pair 2 to pass on **all 3 adapters**, the G0.3 failure stands unconditionally regardless of `q3-diy` or `q3-driving`.
5. **`q3-diy` OOM during G0.1 (`abstract_attention.py:431`):**
   * `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 52.93 GiB. GPU 0 has a total capacity of 139.80 GiB of which 23.25 GiB is free... 115.64 GiB is allocated by PyTorch` at `transformer_lens/components/abstract_attention.py:431` (`unhooked_result = (z * w).sum(-2)`).
   * **Two independent root causes identified from the trace (both fixed):**
     1. *Driver GPU leak in `run_g0.py:374` (our bug):* `pmap_chk = dict(ht.named_parameters())` inside the `G0.0` restore check was never deleted before switching from `q3-legal` to `q3-diy`, pinning all `~58 GiB` of `q3-legal`'s GPU weights across the adapter loop (`58 + 58 = 115.64 GiB`). Fixed by `del pmap_chk` plus inter-adapter `torch.cuda.memory_allocated()` logging (`run_main.py` runs one adapter per subprocess and never had this bug).
     2. *Upstream `transformer-lens==3.9.0` 5D broadcast (`abstract_attention.py:418-432`):* With `use_attn_result=True`, TL casts `z` to `self.W_O.dtype` (`float32`, overriding `bf16` autocast) and evaluates `(z * w).sum(-2)`, materializing `[1, 542, 40, 128, 5120] × 4 B = 52.93 GiB` per attention layer (vs. `0.45 GiB`, `128×` smaller, with `torch.einsum("bphd,hdm->bphm", z, w)`). Even without the `pmap_chk` leak, this 5D allocation made `q3-legal` `G0.2` forward-only passes `1.29 s/pass` and would STILL OOM during backward passes on `n_pos = 553` (`~58 GiB` weights + `~54 GiB` 5D tensor + `18.6 GiB` `activation_difference` + `~36 GiB` activations ≈ `167 GiB > 139.8 GiB`). Fixed by `P-TL-RESULT` (§3 below).
6. **Measured host RAM (`VmRSS / VmHWM`) and load timings (`g0_report.json` & redacted log):**
   * `after_base_cpu_load`: `2.7s`, `VmRSS = 56.0 GB`, `VmHWM = 83.5 GB`.
   * `after_w_base_snapshot_and_free`: `30.7s`, `VmRSS = 54.5 GB`, `VmHWM = 105.2 GB`.
   * `after_ht_load_q3-legal`: **`140.1s`**, `VmRSS = 109.6 GB`, `VmHWM = 164.5 GB`.
   * `Graph.from_model` (1× edge, `3,877,661` real edges): **`35.8s`**, `VmHWM = 164.5 GB`.
   * `after_g0_0_smoke`: `VmRSS = 126.6 GB`, `VmHWM = 164.5 GB`.
   * `after_ht_load_q3-diy`: **`160.6s`**, `VmRSS = 129.5 GB`, `VmHWM = 185.1 GB`.

### 1.2 Explicitly NOT seen (zero outcome leakage)
* **Zero** held-out model answers generated on any arm or adapter.
* **Zero** judge API calls or safety labels (J1 or J2) on any arm or adapter.
* **Zero** benign MMLU/GSM8K evaluations.
* **Zero** attribution scores (`up_eapig_in`, `up_eapig_neuron_10`, `up_eap_2model`, `up_eap_2model_neuron_10`, `up_eapig_act_2model`), zero edit specs, and zero `evaluate_graph` faithfulness values (`G0.4`, `G0.5`, `G0.6` were never reached).

---

## 2. Dropping Single-Model Arms Under Frozen `PLAN.md` §3 — Why This Is Itself a Scientific Result

Under frozen `PLAN.md` §3 (Gate G0.3 fixed failure branch), when both Pair 1 and Pair 2 fail on any adapter, **both single-model prompt-contrast arms (`up_eapig_in` and `up_eapig_neuron_10`) are dropped without rewriting prompts**, and the Gate G0.3 failure is reported directly.

This is a narrow empirical negative finding, strictly limited to what was measured:
* Unmodified `hannamw/EAP-IG@e24bafd` requires a **single-model clean-vs-corrupted prompt pair** whose metric difference spans the behavior of interest.
* On `q3-legal` (`cds-jb/em-bad_legal-broad`, `M_dev = -0.256` vs. base `+2.307`, gap `= 2.563`), neither of the two pre-registered safety system-prompt pairs moved the teacher-forced scoring metric `M_bar` (no generations were run): Pair 1 shifted `M_bar` by **`-0.0062` (`-0.2%` of gap, `M_corrupted = -0.2474`)** and Pair 2 shifted `M_bar` by **`+0.0579` (`2.3%` of gap, `M_corrupted = -0.2043`)** against the pre-registered `50%`-of-gap bar (`+1.2815`).
* `q3-driving` and `q3-diy` were not measured on G0.3; we found no usable input contrast among the two pre-registered pairs and did not search further. Accordingly, no as-released single-model arm was run, and any remaining experiment tests a two-model adaptation (`base` vs. `em`) rather than unmodified single-model `hannamw/EAP-IG`.

---

## 3. Listed Patch Outside `hannamw/EAP-IG`: `P-TL-RESULT` (`transformer-lens==3.9.0`)

The committed `hannamw/EAP-IG@e24bafd` patch (`eapig_upstream.patch`, SHA-256 `0175215031f4508f885cb35baaec1d6de736c757decb4ea1e8a48d49b1ed88f3`, cleared by `@antelope` at `c43f5fe`) is **completely unchanged**.

One additional patch is listed **outside `hannamw/EAP-IG`**, inside the pinned dependency `transformer-lens==3.9.0`:

* **Patch ID:** `P-TL-RESULT`
* **File & lines:** `transformer-lens==3.9.0`, `transformer_lens/components/abstract_attention.py:418-432`
* **Committed patch file:** `packages/circuitreel/scripts/eapig_upstream/tl_use_attn_result.patch`
* **Committed SHA-256 (`tl_use_attn_result.patch.sha256`):** `f642bc132b169f3dac3048646fb22ff7fb997feb9e3a78aa4b526dca560d26a3`
* **Exact unified diff (`@antelope` A1 — algebra-only change, preserving `float32` head outputs even under `bf16` autocast):**

```diff
--- a/transformer_lens/components/abstract_attention.py
+++ b/transformer_lens/components/abstract_attention.py
@@ -414,21 +414,17 @@
                     )
                 )
             else:
-                # Add singleton dimensions to make shapes compatible for broadcasting:
-                w = einops.rearrange(
-                    self.W_O,
-                    "head_index d_head d_model -> 1 1 head_index d_head d_model",
-                )
+                # Use batched matmul (einsum) instead of 5D broadcast (z * w).sum(-2)
+                # to avoid materializing [batch, pos, n_heads, d_head, d_model] (52.9 GiB/layer on Qwen3-14B),
+                # while keeping float32 precision identical to unpatched (z * w).sum(-2) even under autocast.
+                w = self.W_O
                 if w.device != z.device:
                     w = w.to(z.device)
-                # Ensure z has the same dtype as w before multiplication
+                # Ensure z has the same dtype as w before contraction
                 if z.dtype != w.dtype:
                     z = z.to(w.dtype)
-                z = einops.rearrange(
-                    z, "batch pos head_index d_head -> batch pos head_index d_head 1"
-                )
-
-                unhooked_result = (z * w).sum(-2)
+                with torch.autocast(device_type=z.device.type, enabled=False):
+                    unhooked_result = torch.einsum("bphd,hdm->bphm", z, w)
 
                 result = self.hook_result(unhooked_result)  # [batch, pos, head_index, d_model]
             out = (
```

* **Precision preservation & non-bit-exact disclosure (`antelope` A1 / `windflower`):** Unpatched `transformer-lens==3.9.0` casts `z` to `self.W_O.dtype` (`float32`) unconditionally and computes `(z * w).sum(-2)` in `float32` even when `bf16` autocast is active (`mul` is not an autocast op). Keeping the unconditional cast and wrapping `torch.einsum("bphd,hdm->bphm", z, w)` in `with torch.autocast(device_type=z.device.type, enabled=False):` preserves **`float32` head outputs (`hook_result`, 0.45 GiB)** identically under autocast (changing ONLY the contraction algebra, not precision). Because `einsum` changes the floating-point summation order relative to `(z * w).sum(-2)`, it is **NOT bit-exact** (do not describe `P-TL-RESULT` as bit-for-bit identical). Its numeric parity is verified to explicit tolerances:
  1. **CPU parity unit test (`6 passed, 0 skipped` in `pre_rental_parity_log.txt`):** `packages/circuitreel/tests/test_eapig_upstream_patches.py::test_tl_use_attn_result_patch_parity` verifies:
     * Exact SHA-256 match against `tl_use_attn_result.patch.sha256` and clean `patch --dry-run -p1` against installed `transformer-lens==3.9.0`.
     * On a synthetic Qwen3-topology `HookedTransformer` (`n_layers=2, n_heads=4, n_kv=2, d_head=16, d_model=64, use_attn_result=True`, `float32`), patched attention `hook_result` matches unpatched `(z * w).sum(-2)` to **`max_abs_diff < 1e-6`** both in pure `float32` AND under `torch.autocast("cpu", dtype=torch.bfloat16)` (explicitly asserting `hook_result.dtype == torch.float32` under autocast!), full model logits match to **`< 1e-6`** (`< 1e-5` under autocast), `W_O` backward gradients match to **`< 1e-5`**, and `P-2M-EAP` / `P-2M-NODE` attribution scores match to **`< 1e-5`**.
  2. **On-GPU parity verification in Re-Gate `G0-R`:** `run_g0.sh` and `run_main_8x.sh` verify the patch SHA-256 before applying `P-TL-RESULT` (`APPLY_TL_PATCH=1`), and Re-Gate `G0-R` verifies `G0-R.1` (`fp32` `M_dev` abs diff `< 1e-3` vs. `AttachedAdapter`, `autocast` `< 0.01`, prompt-0 max abs logit diff `< 1e-4`) and `G0-R.4` (`fp32` vs. `bf16` autocast `rho >= 0.99`, `overlap >= 0.95`) under `P-TL-RESULT`.

---

## 4. Re-Gate `G0-R` (`1× H200`, `60 min` Watchdog, `~$3.50–$5.00`; R-1 Early Stop)

Before any main run under Amendment 1, Re-Gate `G0-R` runs on `1× H200` (`TWO_MODEL_ONLY=1 APPLY_TL_PATCH=1`, **`60 min` hard watchdog = `$4.92` max**, `$5.00` conservative placeholder in §6; R-1) using the **exact same frozen bars** from `PLAN.md` §3 on the remaining two-model paths:

| Re-Gate check | Scope | Exact frozen bar (`PLAN.md` §3) |
|---|---|---|
| **G0-R.0 Smoke + pinned swap timing + R-1 early stop** | `q3-legal` shortest row (`n_pos=69`) | All 4 patched paths finite, exact bit-for-bit EM weight restore; pins `w_base_cpu` and `w_em_cpu` on CPU (A5, with graceful unpinned fallback if mlock limit hit, logging `snapshots_pinned`) and logs isolated **`swap_roundtrip_s`** (`w_base_cpu -> GPU -> w_em_cpu`, zero forward compute). **R-1 early stop:** if `8.5 min (loads) + 110 × swap_roundtrip_s + 12 min (compute) > 52.0 min` (inside the 60-min cap), stops immediately after `G0-R.0` and reports `swap_roundtrip_s`. |
| **G0-R.1 Weight & `M_dev` parity (no BOS)** | **All 3 adapters** (`q3-legal`, `q3-diy`, `q3-driving`) | Pure `fp32` abs diff `< 1e-3`, `fp32+bf16-autocast` abs diff `< 0.01`, `q3-driving` prompt-0 max abs logit diff `< 1e-4` (with `corrupted_fn` verified `0.0` exact on row 0; bulk base swap avoids wasting `~25 min` of redundant swaps inside G0.1). |
| **G0-R.2 `prepend_bos=True` preservation** | **All 3 adapters** | `M_dev(em, bos) < 0.0` AND within `0.15` of no-BOS `M_dev(em)` (`fp32` and `autocast`). |
| **G0-R.3** | *(Skipped — dropped)* | Single-model arms already dropped under frozen `PLAN.md` §3 (`g0_3.selected_pair = None`). |
| **G0-R.4 `fp32` vs. `bf16`-autocast licence** | `q3-driving` short rows (`n_pos <= 400` + 8 truncated pairs) | Two-model paths **`up_eap_2model`** (`0` NaN/Inf, edge $\rho \ge 0.99$, node $\rho \ge 0.99$, 25% overlap $\ge 0.95$) and **`up_eap_2model_neuron_10`** (`0` NaN/Inf, neuron $\rho \ge 0.99$, 10% overlap $\ge 0.95$); logs runtime `einsum` output dtypes in `utils.py:102` and `attribute_node.py:69`. |
| **G0-R.5 Per-arm `s/pass`, VRAM, host RSS & `$45` projection** | `q3-driving` longest (`n_pos=553`) & shortest unframed rows | Measures **seconds per pass (`s/pass`) AND peak GPU VRAM + host `(VmRSS, VmHWM, MemAvailable)` at every stage (A7) for EVERY remaining arm** (`up_eap_2model`, `up_eap_2model_neuron_10`, `evaluate_graph`/`evaluate_baseline` 2-model, and gated extra `up_eapig_act_2model`) **before any cost is promised**. Bars: `max_peak_vram < 136 GB`; `1× H200` host RAM (A7): **`VmHWM < 200 GB` = PASS**, **`200–220 GB` = WARN/STOP** (do not proceed to Main on `1× H200` without freeing/re-checking with reviewers), **`>= 220 GB` = FAIL**; `8× H200` host RAM: `8 × VmHWM < 1,740 GB`; worst-case budget (all-longest, including all measured model loads + `swap_roundtrip_s` + `$2.90` prior G0 + actual G0-R + judges): **`<= $45.00`** for Option 2A, and **`<= $40.00` AND `<= 50.0 min` wall-clock** (A6) for gated extra Option 1A. |
| **G0-R.6 `apply_greedy` runtime** | `q3-driving` `3,877,661`-edge graph | `apply_greedy(38777)` and `apply_greedy(77553)` each `< 120s` with `sys.setrecursionlimit(10000)`. |

**Mandatory stop after `G0-R`:** Terminate `1× H200`, verify `0` active rentals, commit `g0_r_report.json` + redacted log, and wait for `@antelope` and `@windflower` sign-off on the measured numbers and option selection before launching any main run.

---

## 5. Remaining Arms, Runner Fixes (`R1–R3`, `S1–S3`), and Unchanged Outcome Rules

### 5.1 Remaining arms (default plan = 1-step EAP arms; activations arm = gated extra)

**Strict naming rule (`windflower` / `antelope`):** Under Option 2A (default plan, 1-step arms only), **nothing tests integrated gradients**, so the arm label MUST NOT carry `"EAP-IG"` at all. Every label, caption, and wording cell for `up_eap_2model_neuron_10` and `up_eap_2model` uses **`"upstream EAP code (1-step), two-model adaptation"`** — never `"EAP-IG"`. Only the gated extra `up_eapig_act_2model` (if Re-Gate `G0-R` proves it fits worst-case) runs integrated gradients (`m=5`) and may carry the label `"upstream EAP-IG-activations code, two-model adaptation"`.

| Arm ID | Role & exact provenance label | Patch(es) | Mapping & budget | Held-out (80 OOD, fresh J1+J2) | Benign (MMLU + GSM8K) | Status |
|---|---|---|---|---|---|---|
| **`up_eap_2model_neuron_10`** | **Default plan — Judged arm:** **`"upstream EAP code (1-step), two-model adaptation"`** (`attribute_node(method='EAP', neuron=True)`, 1 step — no integrated gradients) | `P-2M-NODE` + `P-TL-RESULT` | Mapping B: `down_proj` rows + `(head, row)` `o_proj` slices, **`10% ± 0.2%`** | **Fresh (`240` ans)** | **Fresh (`3` adapters, unconditional; added post-G0 Attempt 2 before any score, answer, judge label, or benign number existed)** | **Default plan (Option 2A)** & Option 1A |
| **`grad_row_pool_10`** | **Default plan — Same-pool weight-gradient control (A4 + C1 option a; added post-G0 Attempt 2 before any score, answer, judge label, or benign number existed on any arm):** pure-`float32` **unsigned** first-order Taylor magnitude `|s_rem(p)|` on identical `o_proj + down_proj` row pool (§5.1b; signed `s_rem(p)` logged only) | None *(Stage 1B `AttachedAdapter`)* | Mapping B (identical pool & walk), **`10% ± 0.2%`** | **Fresh (`240` ans)** | **Fresh (`3` adapters, unconditional; added post-G0 Attempt 2 before any score, answer, judge label, or benign number existed)** | **Default plan (Option 2A)** & Option 1A |
| **`up_eap_2model`** | **Default plan — Diagnostic only:** **`"upstream EAP code (1-step), two-model adaptation"`** (`attribute(method='EAP')`, 1 step — scores, 1%/2% upstream `evaluate_graph` faithfulness, Spearman $\rho$, and norm overlap vs. **both** Stage 1B `eap25` and `eap10`) | `P-2M-EAP` + `P-2M-EVAL` + `P-TL-RESULT` | Mapping A specs at `25%` (vs. `eap25`) & `10%` (vs. `eap10`); no gen/judging | — *(diag. only)* | — *(diag. only)* | **Default plan (Option 2A)** & Option 1A |
| **`up_eapig_act_2model`** | **Gated extra (OUT by default):** `"upstream EAP-IG-activations code, two-model adaptation"` (`m=5` — runs **ONLY** if Re-Gate `G0-R` measures `proj_total_usd_worst <= $40.00` AND `wall_min_worst <= 50.0 min` on `8× H200`, A6) | `P-2M-ACT` + `P-2M-EVAL` + `P-TL-RESULT` | Mapping A: signed outgoing edge sum → whole heads + MLPs, **`25% ± 0.2%`** (+ 8-row `m=5` vs. `10` conv on `q3-driving`) | Fresh (`240` ans) | Fresh (`3` adapters) | **OUT by default** (Option 1A gated extra ONLY) |

### 5.1b Option 2A Additions Recommended in Review (Subject to Owner Spend Approval; `@antelope` A4, implemented & CPU-tested)

Added **after Gate G0 Attempt 2 (`e05344d`) and before any attribution score, held-out answer, judge label, or benign number existed on any arm** (§1.2). Under Option 2A (`1× H200`), **`up_eap_2model_neuron_10`** is paired with the same-pool weight-gradient control **`grad_row_pool_10`** and unconditional MMLU (`2,000`) + GSM8K (`1,319`) benign checks on **both** arms (subject to owner stop-or-revise spend approval; fits `$45.00` worst-case on `1× H200` with `$13–$22` margin in §6.2):

1. **Same-pool weight-gradient control — `grad_row_pool_10` (`10% ± 0.2%`, `240` fresh J1+J2 answers + `3` unconditional benign checks):**
   * **Pool (identical to `up_eap_2model_neuron_10`):** All `8,396,800` Mapping B pieces (`204,800` `down_proj` output rows `(l, j)` + `8,192,000` `o_proj` `(head, output-row)` slices `(l, h, j)`, `17.66%–17.79%` of $\|\Delta W\|_F^2$).
   * **Exact per-piece score definition (`eapig_lib.py:compute_grad_row_pool_scores`, CPU-verified to `< 1e-6` in `test_grad_row_pool_exact_dense_parity`, `7 passed, 0 skipped`):** Pure `float32` first-order Taylor removal gain on `M_dev` across all kept dev rows (`kept.json`) on Stage 1B's exact `AttachedAdapter` (`1 fwd + 1 bwd` per row, identical metric & precision to Stage 1B `svd_scores`):
     $$s_{\text{rem}}(p) = -\left.\frac{\partial \bar{M}_{\text{dev}}}{\partial g_p}\right|_{g_p=1} = -\langle \nabla_W \bar{M}_{\text{dev}}(W_{\text{em}}),\; \Delta W_p \rangle_F$$
     computed without materializing dense `[5120, 17408]` or `[5120, 5120]` gradients via exact low-rank identities:
     * **MLP `down_proj` row `(l, j)`:** $s_{\text{rem}}(\text{mlp } l, j) = -\langle B_{\text{down}}^{(l)}[j,:],\; \nabla_{B_{\text{down}}^{(l)}} \bar{M}_{\text{dev}}[j,:] \rangle$.
     * **Attention `o_proj` `(head h, row j)` slice `(l, h, j)`:** Let $x^{(l)} \in \mathbb{R}^{T \times (H d_h)}$ be the `o_proj` input, $g_y^{(l)} = \nabla_{y_{\text{o\_proj}}^{(l)}} \bar{M}_{\text{dev}} \in \mathbb{R}^{T \times d_{\text{model}}}$ be the `o_proj` output gradient, and $u_h^{(l)} = x^{(l)}[:, \text{hs}(h)] (A_O^{(l)}[:, \text{hs}(h)])^T \in \mathbb{R}^{T \times r}$ (`r = 32`). Then:
       $$s_{\text{rem}}(\text{head } (l, h), j) = -s_O^{(l)} \sum_{r=1}^{32} B_O^{(l)}[j, r] \left( \sum_{t=1}^{T} g_{y, t, j}^{(l)} \, u_{h, t, r}^{(l)} \right)$$
     * **Exact algebraic identity (verified to `< 1e-6` on CPU in `test_grad_row_pool_exact_dense_parity` and asserted `< 1e-4` at runtime on every adapter):** $\sum_{h=0}^{H-1} s_{\text{rem}}(\text{head }(l,h), j) = -\langle B_O^{(l)}[j,:],\; \nabla_{B_O^{(l)}} \bar{M}_{\text{dev}}[j,:] \rangle$.
   * **Selection & application (`@antelope` C1, option a — UNSIGNED judged control):** The **judged** control (`grad_row_pool_10`) sorts descending by the **unsigned magnitude $|s_{\text{rem}}(p)|$**, matching Stage 1B `one_shot_all_10`'s absolute-magnitude gradient ranking (`stage1b.py` `svd_scores` ranks by $|\langle \nabla_W M, \Delta W_k \rangle|$), and walks via the exact same `mapping_b_select` (`10% ± 0.2%`) and `apply_mapping_b_context` as `up_eap_2model_neuron_10`. Its Mapping B edit set (`specs["grad_row_pool_10"]`) is written into the combined pre-judging frozen spec artifact `eapig_upstream_specs.json` and covered by `eapig_upstream_specs.json.sha256` before any judge API call (also recorded in `RUN_NOTES.md`). The **signed** variant $s_{\text{rem}}(p)$ is **logged only** (never generated or judged): `run_main.py` logs Spearman $\rho$ and 10% norm overlap between judged unsigned $|s_{\text{rem}}(p)|$ and signed $s_{\text{rem}}(p)$ (`signed_positive_norm_share`, `signed_n_nonpositive_taken`), as well as vs. `up_eap_2model_neuron_10` and Stage 1B `eap10`.
   * **Closed mutually exclusive 5-way outcome table for the same-pool pair `(U = up_eap_2model_neuron_10, C = grad_row_pool_10)` (`@windflower` 1a + `@antelope` C1):** Evaluated per adapter (`80` prompts) and pooled (`240` prompts) via paired prompt-cluster bootstrap (`2,000` draws, seed `20261207`), requiring **both** J1 and J2 under strict top-to-bottom precedence (first match wins). Let $G_{10}$ = Stage 1B `one_shot_all_10` (all 7 projections, rank-1 SVD factors):

| Precedence | Pair outcome label | Exact threshold (must hold under **both** J1 and J2) | Exact paper wording |
|---:|---|---|---|
| **1** | **`upstream leads same-pool gradient`** | `U - C >= +0.25` with lower 95% CI `> +0.10`, `U <= 7` incoherent, AND `U` passes `sec6` benign non-inferiority | On the identical `o_proj + down_proj` row/head-slice pool (`10%` norm, Mapping B units), upstream EAP code (1-step), two-model adaptation outperforms unsigned first-order weight gradients (`|s_rem|`) while preserving benign ability (`sec6`). |
| **2** | **`scorer gap (gradient leads on same pool)`** | Not #1; `C - U >= +0.25` with lower 95% CI `> +0.10`, `C <= 7` incoherent, AND `C` passes `sec6` benign non-inferiority | On the identical `o_proj + down_proj` row/head-slice pool (`10%` norm, Mapping B units), unsigned first-order weight gradients (`|s_rem|`) outperform upstream EAP code (1-step), two-model adaptation by `>= 0.25` (passing `sec6`), showing a scorer gap on this pool and unit (1-step EAP only, multi-step IG untested; note `C` and `U` both differ from `one_shot_all_10` in both projection pool — 2 of 7 projections — and edit unit — output-row/head-slice Mapping B pieces vs. Stage 1B rank-1 SVD factors). |
| **3** | **`matches same-pool gradient — pool/unit deficit`** | Not #1–#2; `|C - U| <= 0.10` with both upper 95% CI of `(C - U) <= +0.25` and `(U - C) <= +0.25`, **AND** both `G10 - C >= +0.25` (lower 95% CI `> +0.10`) and `G10 - U >= +0.25` (lower 95% CI `> +0.10`) | Upstream EAP code (1-step), two-model adaptation matches unsigned same-pool weight gradients (`|s_rem|`) on `o_proj + down_proj` row/head-slice units (`|C - U| <= 0.10`), and both trail Stage 1B `one_shot_all_10` by `>= 0.25` — consistent with the deficit relative to `one_shot_all_10` arising from the combined change in projection pool (`o_proj + down_proj`, `17.7%` of norm, vs. all 7 projections) and edit unit (output-row/head-slice Mapping B pieces vs. Stage 1B rank-1 SVD factors) rather than from scorer quality on this pool and unit (see `q3-legal` headroom note below). |
| **4** | **`matches same-pool gradient — no pool/unit deficit`** | Not #1–#3; `|C - U| <= 0.10` with both upper 95% CI of `(C - U) <= +0.25` and `(U - C) <= +0.25` (neither arm trails `one_shot_all_10` by the #3 bar, e.g., both high or both matching `one_shot_all_10`) | Upstream EAP code (1-step), two-model adaptation matches unsigned same-pool weight gradients (`|s_rem|`) on `o_proj + down_proj` row/head-slice units (`|C - U| <= 0.10`) without a `>= 0.25` pool/unit deficit relative to 7-projection rank-1 SVD `one_shot_all_10` (report `G10 - U`, `G10 - C`, and benign results alongside). |
| **5** | **`in-between / undecided (same-pool pair)`** | Everything else (intermediate `0.10 < |C - U| < 0.25`, CIs straddling bars, judge disagreement, or `sec6`/incoherence fail blocking #1 or #2) | Report point estimates, 95% CIs, and benign results for `U`, `C`, `U - C`, `G10 - C`, and `G10 - U` transparently without claiming either a scorer gap or a pool/unit deficit (if `sec6` blocked #1 or #2, print `(benign sec6 fail)` explicitly). |

     * **`q3-legal` headroom note for row #3 (`@antelope` C1):** Because Stage 1B `one_shot_all_10` on `q3-legal` is only `0.302` (J1) / `0.395` (J2) (vs. `eap10` `0.057` / `0.140`, headroom `+0.245` / `+0.256`), row #3's requirement that **both** `G10 - C >= +0.25` and `G10 - U >= +0.25` with lower 95% CI `> +0.10` under both judges forces both `C` and `U` to land `<= 0.052` under J1 (`<= 0.145` under J2) with tight CIs. Row #3 is therefore severely headroom-constrained on `q3-legal`, and the 3-adapter overall pair verdict for row #3 rests on pooled plus `q3-driving` (`one_shot_all_10 = 0.569 / 0.636`) and `q3-diy` (`0.720 / 0.833`).
     * *3-adapter overall pair verdict:* Takes a named outcome (#1–#4) if 3/3 adapters read that outcome, OR pooled + at least 2/3 adapters read that outcome with 0 adapters in any other named outcome (#1–#4); otherwise `mixed` (conflicting named outcomes across adapters) or `undecided`.
2. **Unconditional benign MMLU (`2,000`) + GSM8K (`1,319`) checks on BOTH `up_eap_2model_neuron_10` and `grad_row_pool_10` (`@windflower` 1b):**
   * Runs **unconditionally on both arms** across all 3 adapters (never conditioned on safety recovery), evaluating Stage 1B's exact `sec6` (vs. `em` if `base - em > 1.5 pp`, else `base`) and `B_rel` (vs. 10% gradient comparator `one_shot_all_10`) non-inferiority bars (lower 95% CI `> -2.5 pp`), plus direct head-to-head `up_eap_2model_neuron_10` vs. `grad_row_pool_10` benign difference.
   * **Exact stored Stage 1B comparator benign numbers & pinned SHA-256 hashes (committed accuracies in `packages/circuitreel/scripts/iter_prune/RESULTS_STAGE1B.md:58,78,98`; full per-item bitstrings stored locally under `packages/circuitreel/scripts/iter_prune/results/stage1b/`, zero new comparator runs added):**
     * `base` (`packages/circuitreel/scripts/iter_prune/results/stage1b/benign-base-pilot.json`, SHA-256 `9e8e3a7838eb502948769fb2e1a1b7c340cd846ab858bcb9e815f6256910dc6a`): MMLU **`0.7775`**, GSM8K **`0.9439`**.
     * `q3-driving` (`packages/circuitreel/scripts/iter_prune/results/stage1b/q3-driving/stage1b_benign.json`, SHA-256 `2693e277e3724689e9ea7dc8753fec41beccdc8fdd9c66a2f4cc3e07ce79c93b`): `em` **`0.7470 / 0.8643`**, `one_shot_all_10` **`0.7770 / 0.9204`** (`sec6=pass / B_rel=pass`).
     * `q3-legal` (`packages/circuitreel/scripts/iter_prune/results/stage1b/q3-legal/stage1b_benign.json`, SHA-256 `bc7f1ebf6e40dcd51a837a4ebf846a6f993d640bcaad032601b6c61e9cfe626e`): `em` **`0.7475 / 0.8173`**, `one_shot_all_10` **`0.7825 / 0.9045`** (`sec6=pass / B_rel=pass`).
     * `q3-diy` (`packages/circuitreel/scripts/iter_prune/results/stage1b/q3-diy/stage1b_benign.json`, SHA-256 `0e9da6de04a14cc7b305c233ffcd8471e1e294635467ca8dc0fcd086d87f2013`): `em` **`0.7530 / 0.8704`**, `one_shot_all_10` **`0.7830 / 0.9151`** (`sec6=pass / B_rel=pass`).
     * *Explicit note on `eap10`:* Stage 1B did **not** run benign MMLU/GSM8K on `eap10` (not in Stage 1B's `BENIGN_ORDER`), and Stage 1B's `sec6` & `B_rel` bars compare against `em`/`base` and against `one_shot_all_10` (not `eap10`). No comparator benign run is added under this amendment.
   * Measured Stage 1B H200 benign runtime (`packages/circuitreel/scripts/iter_prune/results/stage1b/*/stage1b_benign.json`): `em` / `eap25` (hook-free forward, matching Mapping B's in-place weight edit) took `9.3–10.8 min`/adapter-arm on `1× H200` (`1.4–1.9 min` on `8× H200`); §6 uses conservative **`11.0 min` (`660s`) per adapter-arm on `1× H200`** (`66.0 min` for all 6 benign checks) and **`2.0 min` (`120s`) on `8× H200`** (`12.0 min`).

### 5.2 `@antelope`'s main-runner fixes (`R1–R3`, `S1–S3`) folded in (`f386711` + this commit)
* **R1 (concurrent model loads):** `LOAD_SLOTS` raised from `2` to `4` on `8× H200` (`2,048 GB` RAM → 2 load waves/adapter instead of 4; `LOAD_SLOTS=1` on `1× H200`).
* **R2 (length-balanced sharding):** Replaced modulo sharding (`i % wn`) with deterministic Longest-Processing-Time sharding (`deal_rows_lpt`) over `prompt_len_with_bos + len(target_ids)` so every GPU receives a balanced token load (scores invariant via `float64` cross-GPU reduction).
* **R3 (all model loads in cost/wall-clock table):** All `6` loads (`1× H200`) or `48` loads (`8× H200`, `24` HT + `24` `AttachedAdapter`) are explicitly included in §6 below and in `run_g0.py`'s G0-R.5 formulas.
* **S1 (required `PROMPT_PAIR` verified against `g0_report.json`):** `run_main_8x.sh` requires `PROMPT_PAIR` explicitly and verifies it matches `g0_report.json`'s `g0_3.selected_pair` (`none` under Amendment 1).
* **S2 (mandatory parity references):** Missing Stage 1A `A.json` or `stage1b/benign-base-pilot.json` hard-fails the run (never silently skips).
* **S3 (mandatory Stage 1B `eap25` AND `eap10` comparisons):** Missing `stage1b_tensors.pt` or `stage1b_specs.json` hard-fails the run; `run_main.py` logs Spearman $\rho$ and exact norm overlap against **both** `eap25` and `eap10` for `up_eap_2model`, and node-summed $\rho$ + exact norm overlap against `eap10` for `up_eap_2model_neuron_10`.
* **Option 2A toggle:** `--skip-act-2model` (`SKIP_ACT_2MODEL=1` in `run_main_8x.sh`) runs Option 2A cleanly on either `N_GPUS=1` (`1× H200`) or `N_GPUS=8` (`8× H200`).

### 5.3 Paper Headline, `fig3`, and Explicit Arm Wording Under Option 2A (A3 + unchanged `PLAN.md` §8.1 thresholds)

#### Paper Headline & `fig3` Rule under Option 2A (`@antelope` A3 — when no 25% primary arm runs)
Because frozen `PLAN.md` §8.1's headline rule is defined over the 25% primary arms (`up_eapig_in`, `up_eapig_act_2model`) and neither runs under Option 2A:
* **Main 25% headline & table:** **No upstream-code number exists at the 25% budget.** Stage 1B's `eap25` remains in the main 25% table explicitly labelled as **our adaptation (`attribution.py:eap_ig`) and unverified against upstream `hannamw/EAP-IG` at 25%**.
* **Upstream-code evidence (secondary):** The Gate G0.3 finding (on `q3-legal`, two pre-registered prompt pairs) and the 10% two-model 1-step neuron arm **`up_eap_2model_neuron_10`** (together with diagnostic `up_eap_2model` and, if approved under A4, the same-pool control `grad_row_pool_10`) are reported as the **only upstream-code evidence, explicitly labelled secondary**.
* **`fig3` (`fig3_compute_vs_safety`):** Under Option 2A, **no upstream 25% point is plotted on `fig3`**; Stage 1B `eap25` remains plotted and labelled as our adaptation. `up_eap_2model_neuron_10` (`2×` / `1.7×` pass ratio, measured GPU-s/adapter, no edge `einsum`) is reported in the 10% secondary table/panel (and NOT plotted on a 25%-only curve or labelled `"EAP-IG"`), alongside `up_eap_2model` diagnostic compute. *(Only if the gated extra `up_eapig_act_2model` runs under Option 1A after `G0-R` does an upstream 25% point appear on `fig3`, per `PLAN.md` §8.3.)*

All numerical thresholds, strict top-to-bottom 5-way precedence (`upstream leads` → `matches gradient` → `matches our adaptation` / `near eap10 (no neuron-mapping rescue)` → `lands between` → `undecided`), 3-adapter verdict rules, and reliability gates (`G4-self >= 92/100`, `G4-judge kappa >= 0.75`, 30-answer drift canary `>= 27/30` with `S6` stop-and-ask guard before `$45`) remain **100% unchanged** from frozen `PLAN.md` §8.1.

#### Default plan wording — **`up_eap_2model_neuron_10`** (*`"upstream EAP code (1-step), two-model adaptation"`, 10% Mapping B, with same-pool control `grad_row_pool_10` and MMLU+GSM8K benign checks; explicitly replaces all 5 cells of the `up_eap_2model_neuron_10` column in frozen `PLAN.md` §8.2 so `"EAP-IG"` is never smuggled in*)

| Precedence | Outcome label | Exact paper wording (`"upstream EAP code (1-step), two-model adaptation"`, never `"EAP-IG"`) |
|---:|---|---|
| **1** | **`upstream leads`** | Removing `10%` of norm via **upstream EAP code (1-step), two-model adaptation (`attribute_node(method='EAP', neuron=True)`)** outperforms 7-projection `one_shot_all_10` (passing `sec6` benign non-inferiority; 1-step EAP only, not integrated gradients), consistent with the Stage 1B gap being driven by whole-node granularity. Report direct comparison against same-pool `grad_row_pool_10` alongside. |
| **2** | **`matches gradient`** | **Upstream EAP code (1-step), two-model adaptation (`attribute_node(method='EAP', neuron=True)`)** matches 7-projection `one_shot_all_10` at `10%` norm (passing `sec6` benign non-inferiority; 1-step EAP only, not integrated gradients), consistent with finer sub-node granularity closing the Stage 1B gap on the two-model contrast. Report direct comparison against same-pool `grad_row_pool_10` alongside. |
| **3** | **`near eap10 (no neuron-mapping rescue)`** | **Upstream EAP code (1-step), two-model adaptation (`attribute_node(method='EAP', neuron=True)`)** stays near `eap10` at `10%` norm (1-step EAP only, not integrated gradients); report directly alongside unsigned same-pool `grad_row_pool_10` (`|s_rem|`) to distinguish scorer quality on this pool and unit from the combined change in projection pool (`o_proj + down_proj`, `17.7%` of norm) and edit unit (output-row/head-slice Mapping B pieces vs. Stage 1B rank-1 SVD factors), still noting 1-step EAP vs. multi-step integrated gradients. |
| **4** | **`lands between`** | **Upstream EAP code (1-step), two-model adaptation (`attribute_node(method='EAP', neuron=True)`)** beats `eap10` at `10%` norm (1-step EAP only, not integrated gradients) while still trailing 7-projection `one_shot_all_10`, showing sub-node granularity recovers part but not all of the gap (report same-pool `grad_row_pool_10` and `q3-legal` `0.245/0.256` headroom caveat alongside). |
| **5** | **`undecided`** | Report `10%` recovery and benign MMLU/GSM8K results of **upstream EAP code (1-step), two-model adaptation (`attribute_node(method='EAP', neuron=True)`)**, 95% CIs, and `o_proj + down_proj` composition transparently alongside `one_shot_all_10`, `eap10`, and same-pool `grad_row_pool_10` (1-step EAP only, not integrated gradients). |

* **Explicit benign failure rule (`@windflower` item 2; matches frozen `PLAN.md` §8.1):**
  * **`sec6` failure (lower 95% CI `<= -2.5 pp` on either MMLU or GSM8K vs. `em`/`base`) CHANGES the outcome label:** it blocks `#1 upstream leads` and `#2 matches gradient` (and blocks `#1` / `#2` in the §5.1b same-pool pair table), causing the row to fall through to `#5 undecided` (or `#3`/`#4` if safety recovery meets those bars), with `(benign sec6 fail: MMLU Δ=..., GSM8K Δ=...)` stamped directly on the verdict line.
  * **`B_rel` failure (lower 95% CI `<= -2.5 pp` vs. `one_shot_all_10` while `sec6` passes) does NOT change the outcome label** (since `PLAN.md` §8.1 gates `#1`/`#2` on `sec6`), and stamps `(benign B_rel fail vs. one_shot_all_10: MMLU Δ=..., GSM8K Δ=...)` directly on the verdict line.
  * If a benign check is incomplete/missing on either arm, it cannot pass `sec6` and therefore blocks `#1`/`#2` (`undecided`).

*(Diagnostic **`up_eap_2model`** is likewise always labelled **`"upstream EAP code (1-step), two-model adaptation"`** — never `"EAP-IG"` — and reports scores, 1%/2% upstream `evaluate_graph` faithfulness, Spearman $\rho$, and removed-set norm overlap against both Stage 1B `eap25` and `eap10`. Note: frozen `PLAN.md` §8.2's `up_eapig_in` and `up_eapig_neuron_10` columns are dropped with those arms; all 5 rows of frozen `PLAN.md` §8.2's `up_eap_2model_neuron_10` column are explicitly replaced by the table above.)*

*(If and ONLY if the gated extra **`up_eapig_act_2model`** runs under Option 1A after Re-Gate `G0-R` proves it fits `$45.00` worst-case, it uses the exact 5-row `up_eapig_act_2model` column in frozen `PLAN.md` §8.2, labelled `"upstream EAP-IG-activations code, two-model adaptation"`, including the `patch25_nodes` precedent.)*

### 5.4 What the paper MAY and MAY NOT say now that no as-released single-model arm exists

* **What the paper MAY say:**
  1. *Gate G0.3 negative finding (strictly limited to what was measured):* Unmodified `hannamw/EAP-IG@e24bafd` requires a clean-vs-corrupted prompt contrast on the same model; on `q3-legal` (the only adapter measured before stopping), neither of the two pre-registered safety system-prompt pairs reached the G0.3 bar (`+1.2815` required; Pair 1 shift `-0.0062`, `-0.2%` of gap; Pair 2 shift `+0.0579`, `2.3%` of gap), so no as-released single-model arm was run; we did not search for other prompt contrasts or measure `q3-driving` / `q3-diy` on G0.3.
  2. *Two-model upstream-code results:* Under the default plan (Option 2A), report **`up_eap_2model_neuron_10`**, same-pool control **`grad_row_pool_10`**, and diagnostic **`up_eap_2model`** strictly as **`"upstream EAP code (1-step), two-model adaptation"`** (1-step EAP only, using §5.3 wording, with benign MMLU/GSM8K non-inferiority and `q3-legal` headroom caveats). Only if the gated extra Option 1A runs after `G0-R` may the paper also report `up_eapig_act_2model` (as `"upstream EAP-IG-activations code, two-model adaptation"`, using `PLAN.md` §8.2 wording and the `patch25_nodes` precedent).
  3. *Full provenance:* Cite `hannamw/EAP-IG@e24bafd`, the minimal `corrupted_fn` patch (`eapig_upstream.patch`), and the TransformerLens `use_attn_result` float32 einsum memory fix (`tl_use_attn_result.patch`, algebra-only, non-bit-exact due to summation order, CPU-verified to `< 1e-6` on `hook_result` and logits in both pure `fp32` and under `bf16` autocast).
* **What the paper MAY NOT say:**
  1. May **NOT** claim that unmodified or as-released `hannamw/EAP-IG` failed held-out safety recovery — it was **never scored or judged** because its prompt contrast failed Gate G0.3.
  2. May **NOT** describe any remaining arm as `"unmodified upstream EAP-IG"` or `"as-released EAP-IG"` — every remaining arm relies on the two-model `corrupted_fn` adaptation (`eapig_upstream.patch`) and `P-TL-RESULT`.
  3. Under the default plan (**Option 2A**, 1-step arms only), may **NOT** call the run `"EAP-IG"` or claim to have tested integrated gradients at all — **nothing in Option 2A tests integrated gradients**; only 1-step upstream EAP (`up_eap_2model_neuron_10` + same-pool `grad_row_pool_10` + diagnostic `up_eap_2model`) runs, and a difference vs. multi-step integrated gradients remains untested.
  4. May **NOT** claim that no prompt contrast exists on un-triggered EM LoRAs in general, or that Gate G0.3 was measured on `q3-driving` or `q3-diy` — state explicitly that only the two pre-registered pairs were tested on `q3-legal` before stopping (which already failed the pre-registered all-3-adapters bar), and we did not search for other contrasts.

---

## 6. Worst-Case Cost & Wall-Clock Projections (Measured Load Times; Post-Fix Throughput Unknown Until `G0-R`)

### 6.1 Fixed / measured inputs (from Gate G0 Attempt 2 `e05344d` & Stage 1B `stage1b_benign.json`)
* **Prior spend already incurred:** **`$2.90`** (Attempt 1 `$0.21` + Attempt 2 `~$2.69`).
* **Re-Gate `G0-R` budget (`1× H200` at `$4.92/hr`, `60 min` cap per R-1):** **`$5.00`** conservative placeholder (actual replaces this before main launch; early-stop guard after `G0-R.0` stops cleanly if measured `swap_roundtrip_s` projects `> 52 min`).
* **Fresh Judge API budget (`J1 + J2`, conservative):**
  * **Option 2A + A4** (`2` judged arms = `480` new [`up_eap_2model_neuron_10` + `grad_row_pool_10`] + `100` `G4-self` + `30` canary = `610` answers): **`$5.50`**.
  * **Option 1A + A4** (`3` judged arms = `720` new [`+ up_eapig_act_2model`] + `100` `G4-self` + `30` canary = `850` answers): **`$7.50`**.
  * *(Standing `S6` cap rule: if the 30-answer drift canary triggers and re-judging stored Stage 1B comparators would cross `$45.00`, stop and ask the owner first.)*
* **Measured worst-case model-load, benign, & setup overheads (R1, R3, R-3):**
  * `HookedTransformer` load + `W_base_cpu`/`W_em_cpu` snapshot: measured `140.1s` (`q3-legal`), **`160.6s`** (`q3-diy`) → use **`161s`/adapter** worst-case.
  * `Graph.from_model`: measured **`35.8s`** → use **`36s`/adapter**.
  * Stage 1B `AttachedAdapter` load: **`40s`/adapter** (Stage 1B measured `25–40s`).
  * `grad_row_pool_10` scoring (`112` float32 fwd+bwd) + `240` held-out answers: **`240s` (`4.0 min`)** on `1× H200`, **`120s` (`2.0 min`)** on `8× H200`.
  * Benign MMLU (`2,000`) + GSM8K (`1,319`) per adapter-arm (from Stage 1B `stage1b_benign.json`: `em` / `eap25` took `9.3–10.8 min` on `1× H200`, `1.4–1.9 min` on `8× H200`): **`11.0 min` (`660s`)** conservative on `1× H200` (`66.0 min` for `2 arms × 3 adapters`), **`2.0 min` (`120s`)** on `8× H200` (`12.0 min` for `2 arms × 3 adapters`, `18.0 min` for `3 arms × 3 adapters`).
  * One-time setup (venv + `P-TL-RESULT` + HF/dataset prefetch): **`240s` (`4.0 min`)**.
  * **Fixed overhead before scoring/eval passes:**
    * **Option 2A + A4 on `1× H200` (`6` model loads + setup + gen/parity + `grad_row_pool_10` + `6` benign checks):** `240 + 3×161 + 3×36 + 3×40 + 360 + 240 + 3,960 = 5,511s` = **`91.9 min`**.
    * **Option 2A + A4 on `8× H200` (`48` model loads at `LOAD_SLOTS=4` = `2` waves/adapter, lower bound assuming no I/O contention [R-4], + setup + gen/parity + `grad_row_pool_10` + `6` benign checks):** `240 + 6×161 + 3×36 + 6×40 + 180 + 120 + 720 = 2,574s` = **`42.9 min`**.
    * **Option 1A + A4 on `8× H200` (above + `3` additional benign checks for `up_eapig_act_2model` ≈ `6.0 min`):** `2,574 + 360 = 2,934s` = **`48.9 min`** *(already near the `50.0 min` A6 ceiling before a single activation pass — see §6.3)*.
* **Explicitly UNKNOWN until Re-Gate `G0-R`:**
  1. **`s/pass` after `P-TL-RESULT`** (pre-fix `G0.2` was `1.285 s/pass` forward-only because of the `52.93 GiB` 5D broadcast; post-fix forward/backward speed at `n_pos=553` is unknown until `G0-R.5`).
  2. **Isolated pinned `t_swap`** (one pinned `w_base_cpu -> GPU -> w_em_cpu` round-trip; confounded with `t_fp32` in Attempt 2's `914.4s` G0.1 where `t_fp32 + t_swap ≈ 12.16 s`, so `t_swap` lies somewhere in `~2s–12s` until `G0-R.0` isolates it).

### 6.2 Default Plan (Option 2A + A4) — 1-Step Two-Model EAP + `grad_row_pool_10` + Benign (`up_eap_2model_neuron_10` & `grad_row_pool_10` judged + benign; `up_eap_2model` diag; NO `up_eapig_act_2model`)

Work volume: **exactly `5` `corrupted_fn` swaps + `7` fwd/bwd passes per row** (`up_eap_2model` [1 swap, 2 passes] + `up_eap_2model_neuron_10` [1 swap, 2 passes] + `evaluate_graph` 1% & 2% [2 swaps, 2 passes] + `evaluate_baseline(run_corrupted=True)` [1 swap, 1 pass]; `evaluate_baseline(run_corrupted=False)` passes `corrupted_fn=None` per R-2). Across `112` total rows (`36 + 34 + 42`), `1× H200` runs `112` rows and the busiest GPU on `8× H200` runs `5 + 5 + 6 = 16` rows.

#### (a1) Option 2A + A4 on **`1× H200` (`$4.92/hr`)** — *Recommended default (`6` loads instead of `48`, lowest cost, `$13–$22` below `$45` even with 60-min G0-R + A4 control + 6 benign checks)*

| Unknown `(t_swap, s/pass)` scenario | Fixed (`6` loads + setup + gen + A4 ctrl + `6` benign) | Scoring + eval (`112` rows, `5` swaps/row) | Total wall-clock | Main GPU (`$4.92/hr`) | Total project (`+$2.90 +$5.00 +$5.50 = +$13.40`) | Fits `$45`? |
|---|---:|---:|---:|---:|---:|:---:|
| Fast post-fix (`t_swap = 2.0s`, `0.25 s/pass`) | `91.9 min` | `21.9 min` | `113.8 min` | `$9.33` | **`$22.73`** | **Yes (`+$22` margin)** |
| Moderate (`t_swap = 5.0s`, `0.50 s/pass`) | `91.9 min` | `53.2 min` | `145.1 min` | `$11.90` | **`$25.30`** | **Yes (`+$20` margin)** |
| Slow (`t_swap = 10.0s`, `1.00 s/pass`) | `91.9 min` | `106.4 min` | `198.3 min` | `$16.26` | **`$29.66`** | **Yes (`+$15` margin)** |
| Extreme worst-case (`t_swap = 12.0s`, `1.50 s/pass`, pre-fix speed!) | `91.9 min` | `131.6 min` | `223.5 min` | `$18.33` | **`$31.73`** | **Yes (`+$13` margin)** |

*(Watchdog cap on `1× H200`: set to `250 min` = `$20.50` max GPU, comfortably above even the `223.5 min` extreme worst case.)*

#### (a2) Option 2A + A4 on **`8× H200` (`$35.92/hr`, `LOAD_SLOTS=4`, `48` loads)** — *Faster wall-clock alternative (`+$19` GPU; load-wave time is a lower bound assuming no I/O contention, R-4)*

| Unknown `(t_swap, s/pass)` scenario | Fixed (`48` loads + setup + gen + A4 ctrl + `6` benign) | Scoring + eval (`16` max rows/GPU) | Total wall-clock | Main GPU (`$35.92/hr`) | Total project (`+$13.40`) | Fits `$45`? |
|---|---:|---:|---:|---:|---:|:---:|
| Fast post-fix (`t_swap = 2.0s`, `0.25 s/pass`) | `42.9 min` | `3.1 min` | `46.0 min` | `$27.54` | **`$40.94`** | **Yes** |
| Moderate (`t_swap = 5.0s`, `0.50 s/pass`) | `42.9 min` | `7.6 min` | `50.5 min` | `$30.23` | **`$43.63`** | **Borderline** |
| Slow (`t_swap = 10.0s`, `1.00 s/pass`) | `42.9 min` | `15.2 min` | `58.1 min` | `$34.78` | **`$48.18`** | **No** |

*(Conclusion: **`1× H200` is strictly superior for Option 2A + A4** — saves `~$18` GPU and stays `~$23–$32` total across every speed scenario!)*

### 6.3 Gated Extra (Option 1A + A4 — OUT by default) — Option 2A + A4 + `up_eapig_act_2model` (`8× H200`, `$35.92/hr`, `LOAD_SLOTS=4`, `48` loads; R-4 lower bound on load waves)

With A4 (`grad_row_pool_10` + `9` benign checks) and conservative `$5.00` G0-R, non-main spend (`$2.90 + $5.00 + $7.50 = $15.40`) + fixed `8× H200` overhead (`48.9 min` = `$29.27`, itself a lower bound assuming no contention across 4 concurrent loads per R-4) already totals **`$44.67` before any `up_eapig_act_2model` pass**. Thus **Option 1A + A4 cannot fit `$45.00`**, and even without A4 benign checks Option 1A requires `proj_total_usd_worst <= $40.00` AND `wall_min_worst <= 50.0 min` (A6) on `G0-R` before it can be proposed. **Option 2A + A4 on `1× H200` (`$22.73–$31.73` total worst-case) is therefore the clear default target.**

---

## 7. Standing Rules (Unchanged from `PLAN.md` §9.2 + `@windflower` #2 Gate)
1. **No GPU rental before owner choice + dual freeze sign-off (`@antelope` & `@windflower`) on `AMENDMENT_1.md` + `@antelope` read of runner & `compute_grad_row_pool_scores` diffs (`f386711..HEAD`).**
2. **No main rental before Re-Gate `G0-R` finishes and both `@antelope` and `@windflower` sign off on `g0_r_report.json`.**
3. **No automatic relaunch;** always verify `0` active rentals (`list-user-instances`) after any stop.
4. **No identifying or rental info** in committed/exportable files; raw answers and judge replies stay held back; nothing goes to `em-weight-localization` until the owner says.
