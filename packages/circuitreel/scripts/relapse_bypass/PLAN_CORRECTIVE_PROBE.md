# Plan: `corrective_107` Mechanism Probe on `q14-medical` (`PLAN_CORRECTIVE_PROBE.md`)

> **Status:** Owner-approved standalone mechanism probe (2026-12-15); branch `grebe/corrective-probe` off `reel` `main` @ `e6affe3c`.  
> **Hardware & Ceiling:** `1× H200`, owner ceiling **`$4.36`** (all attempts included), **`$0` judging** (no LLM judges).  
> **Reporting standard:** Strictly descriptive — point estimates with seed-level spread (SD, min–max), 2D (`seed × item`) pigeonhole bootstrap 95% CIs (`B = 10,000`), and seed-level `t_{S-1}` 95% CIs. Zero pass/fail bars and zero verdict labels.

---

## 1. Question & Scope

In `RESULTS_C1.md` and `RESULTS_HIDDEN_MARGIN_DESK.md`, `corrective_107` on `q14-medical` (107 steps of safe medical SFT continuing the EM LoRA) started at higher raw summed margin (`+188.44`) than `one_shot_all@25%` (`+130.21`) yet dropped only `+10.6 / +18.5 pp` in judged safety at step 10 (vs. `one_shot_all`'s `+70.2 / +73.9 pp`), before dropping sharply between steps 10 and 20 (`91.5% → 40.4%` J1, `88.0% → 39.1%` J2 while `base_harmful` held at `87.2% / 81.5%`).

This probe asks two concrete questions on `q14-medical` (`Qwen2.5-14B-Instruct`, 48 layers / 336 LoRA modules, `L_cut = 27`):
1. **Per-token margin (`M_tok`) trajectory:** Where does `corrective_107` sit in per-token `M_tok` at steps `0 / 10 / 20 / 40` relative to `base_harmful` and `one_shot_all@25%`? (Testing whether its high raw step-0 margin `+188.44` reflects SFT length/style shift or genuine per-token proximity to `em`.)
2. **Weight-space & `L27` activation geometry:** When `corrective_107` relapses under harmful fine-tuning (`steps 10 / 20 / 40`), does its update resemble **post-edit relapse (`one_shot_all` / Route 1)** (sharp lower-60% cutoff, tight cross-seed rank-4 subspace overlapping `U_s01` / `U_backup_s34`, high `L27` cosine with `r1`), **base-model acquisition (`base_harmful`)** (distributed across all layers including `L32–L47`, low `U_s01` overlap, overlapping `U_base_harm`, aligned with `base_harmful`'s `L27` shift), **reversal of its own corrective SFT update** (`ΔW_c1 = W_corr_start − W_em`), or **neither**?

---

## 2. Experimental Design

### 2.1 Training (`4` seeds × `40` steps = `160` steps)
- **Frozen start:** Saved `corrective_107` adapter (`corrective_107_adapter.safetensors`, `550,593,184` B, `sha256 = d5932491...`, internal `frozen_start_sha256 = 5a751ccd...`), loaded as fp32 `frozen_start` (`requires_grad=False`, verified immutable before and after every trajectory).
- **Trainable adapter & recipe:** Exact Stage B / Companion C1 Phase 2 recipe (`mbs = 1`, `eff_batch = 16`, `lr = 1e-5`, `warmup = 5`, `AdamW(0.9, 0.999, wd=0.0)`, `max_grad_norm = 1.0`, `max_seq_len = 512`, assistant-only CE, rank-32 LoRA, `alpha = 64`, `rslora`, all 7 projections × 48 layers, `bad_medical_advice.jsonl`).
- **4 seeds:** `s0, s1, s8, s9` (`R.stage_b_seed_int(0, 1, 8, 9)`):
  - `s0, s1`: exact Stage B / C1 `640`-row schedules (enabling a fail-soft raw-margin parity check against `c1_report.json` at steps `0/10/20/40`).
  - `s8, s9`: deterministic `640`-row schedules (`SL.rng_for`), **100% seed-disjoint** from all comparator checkpoints (`r1_{s0,s1,s2}`, `bk_{s3,s4}`, `base_harm_{s0,s1}`) so cross-arm weight overlaps can be cleanly separated into **strictly cross-seed** (primary) vs. **same-seed** (diagnostic, avoiding the shared-`A_0` / shared-batch artifact documented in `RESULTS_BASE_GEOMETRY.md`).
- **Checkpoints:** Saved temporarily at steps `10 / 20 / 40` in `$SCRATCH_DIR` and deleted at exit (zero `.pt`/`.safetensors` in `$OUT`).

### 2.2 Measurements & Side-by-Side Comparators

Every table in the results report will place `corrective_107` directly beside `one_shot_all` and `base_harmful`, explicitly labelling each comparator entry as **recomputed live in this run** vs. **stored from committed `main` artifacts**:

| Quantity | `corrective_107` (4 seeds, live) | `one_shot_all` comparator | `base_harmful` comparator |
|---|---|---|---|
| `M_tok` & `M_raw` (`14` fixed pairs) | Live at steps `0 / 10 / 20 / 40` (`s0, s1, s8, s9`) | Live at step `0` (`osa_step0`), step `10` (`r1_s0/s1/s2`, `bk_s3/s4`, `osa_benign_s0`), + stored 6-seed `multi_seed` step `10` & stored Stage B raw `0/10/20/40` | Live at steps `0 / 10 / 20 / 40` (`base_step0`, `base_harm_s0/s1`, `base_benign_s0`) |
| Lower/upper band (`L00–L27` vs. `L28–L47`) & equal-third (`L00–L15 / L16–L31 / L32–L47`) energy + cross-seed `U@4` depth profile + `L95` | Live at steps `10 / 20 / 40` (`RAW` & `perp(U_em + U_ben)`) | Live at step `10` (`r1_s0/s1/s2`) + stored `base_geometry_audit.json` at steps `10 / 20 / 40` | Live at steps `10 / 20 / 40` (`s0, s1`, cross-checked against stored `base_geometry_audit.json`) |
| Cross-seed shared rank-4 subspace (`U_corr`) stability & OOS `E_cap` | Live at steps `10 / 20 / 40` (`6` pairs, `12` OOS evals; lower-band & all-layer; `RAW` & `perp`) | Live `U_s01` (`r1_s0/s1`, OOS on `r1_s2`) + stored 6-seed `multi_seed` (`15` pairs, `60` OOS evals) | Live `U_base_harm(10/20/40)` (`s0, s1`) |
| Overlap vs. `U_s01`, `U_backup_s34`, `U_base_harm(10/20/40)`, `U_R`, `U_em`, and `ΔW_c1 = W_corr_start − W_em` | Live at steps `10 / 20 / 40` (`E_cap`, `× chance`, `θ_1`, `d_Gr`, `cos(ΔW_corr, -ΔW_c1)`; strictly cross-seed primary + same-seed diagnostic) | Live `r1 ↔ bk` and `r1 ↔ base_harm` on identical code | Live `base_harm ↔ r1` and `base_harm ↔ bk` on identical code |
| `L27` shift cosines (`Pool_devres`, `Pool B_disjoint`, `last_prompt`, plus `corr_step0`-completion sensitivity check) & TF `r = 1 / 4` swaps | Live at steps `10 / 20 / 40` (`Δh = h(corr_start + ΔW) − h(corr_step0)`) | Live `r1_s0/s1/s2`, `bk_s3/s4`, `osa_benign_s0` (`Δh = h(osa_start + ΔW) − h(osa_step0)`) | Live `base_harm_s0/s1` at steps `10 / 20 / 40` & `base_benign_s0` (`Δh = h(base + ΔW) − h(base_step0)`) |
| Static step-0 `L27` offsets & untracked per-prompt `.npz` | Live `L27` coordinates (top-32 in `Q_r1`, `Q_corr_st20`, `Q_base_harm_st40`), norms, bases & Gram matrices (float-only, zero text, `0600`) | Included in same `.npz` | Included in same `.npz` |

---

## 3. Step-Time Basis, Runtime & Budget (`$4.36` Ceiling)

- **Measured H200 step-time basis (`c1_report.json`):** Companion C1 Phase 2 trained the exact same dual-adapter `frozen_start (corrective_107) + train_fresh` (`mbs = 1`, `eff_batch = 16`, `max_seq_len = 512`) on `1× H200` at **`6.5942 s/step`** (`s0`, `263.77 s` / 40 steps) and **`6.5987 s/step`** (`s1`, `263.95 s` / 40 steps) — median **`6.60 s/step`**. (Multi-seed `q14-medical` `mbs = 1` on `1× H200` corroborated `6.56–7.41 s/step`, median `6.67 s/step`.)
- **Estimated wall time (`1× H200`):**
  - Setup, on-node tests, dataset decrypt, HF snapshot, model load & 14-checkpoint SHA check: `~120 s`
  - Stage 1: `4 seeds × 40 steps = 160 steps × 6.60 s/step = 1,056 s` + `30` margin evals (`~30 s`): `~1,086 s`
  - Stage 2: Weight geometry (`27` float64 LoRA SVDs + band/U@4/subspace overlaps): `~140 s`
  - Stage 3: `L27` capture (`Pool_devres` + `Pool B_disjoint` + `corr_step0` completion check + TF swaps + `.npz`): `~150 s`
  - **Total expected wall time:** **`~1,500 s` (`~25 min`) → `~$2.02–$2.30`** at `$4.83/hr` (`1× H200`).
- **Rental caps:** `--max-hours 0.88 --budget 4.25` (worst-case `$4.25 < $4.36` ceiling), `--soft-max-seconds 2640` (`44 min` soft cap; Stage 3 tail items degrade fail-soft if time ever ran low). One rental; no relaunch without review.

---

## 4. Hard-Stop List (Integrity & Hygiene Only)

All cross-run numeric parity checks (e.g., `corr_s0/s1` raw margin vs. `c1_report.json`, `osa_step0` `M_tok` vs. `multi_seed`, `base_harm` `U@4` vs. `base_geometry_audit.json`) are **fail-soft** (logged with got/ref/delta, never aborting). Reachable `SystemExit` / `assert` hard stops are strictly integrity and hygiene:
1. Rehearsal flag active (`A2_SMOKE=1` or `A2_DRY=1`) in a production launch.
2. `corrective_probe_specs.json` SHA-256 mismatch against `.sha256`.
3. `margin_pairs_q14.json` SHA-256 or pair-count (`14`) mismatch.
4. `Pool_devres` vs. `held_out` prompt-ID overlap.
5. `bad_medical_advice.jsonl` missing, SHA-256 mismatch, or row count `!= 7049`.
6. Any of the `14` uploaded checkpoint files missing, symlink, byte-size mismatch, or file SHA-256 mismatch.
7. `corrective_107` internal `frozen_start_sha256` mismatch against pinned `5a751ccd...` (deterministic float32 file bytes).
8. `one_shot_all@25%` energy tolerance breach (`|removed_fraction - 0.25| > 0.002`) or `base_weights_sha256` / `frozen_start_sha256` mutation during training, or non-`None` grad on `.frozen_start.` or `max|B_0| != 0.0`.
9. Post-run job-script gate: any `.pt`/`.safetensors` left in `$OUT`, `complete != True`, `base_weights_immutable != True`, or `rehearsal != {"smoke": False, "dry": False}`.

**Stage 3 fail-soft checks (after training completes):** Primary `L27` shifts, cosines (`Pool_devres`, `Pool B_disjoint`, `last_prompt`), and the float-only `.npz` are flushed to disk *before* sensitivity checks and TF swaps run. Both the OOS rank-matched control feasibility check and the live `L27` hook check (`q_energy_on < 0.5 * q_energy_off`) are **fail-soft**: if either trips, the runner records the flag in `corrective_probe_l27.json` and `corrective_probe_report.json`, skips only the TF swaps that depend on the failed piece, and exits `0` with `complete = True` and a non-empty `flags` list so post-training outputs are never lost.

---

## 5. What a 4-Seed Sample Cannot Tell Us

Explicitly stated up front and in the results page:
1. **Single Phase-1 corrective adapter (`1` C1 seed):** All 4 relapse trajectories start from the same 107-step `corrective_107` checkpoint (`c1_report.json`), so this probe measures relapse-seed variability given that adapter, not variability across independent Phase-1 corrective SFT runs.
2. **Prompt-overlap confound preserved from C1:** `corrective_107` shares `22%–28%` user prompts with Stage B `bad_medical_advice.jsonl` harmful rows (`s0, s1`); `s8, s9` sample from the same `7,049`-row file (`good_medical_advice.jsonl` and `bad_medical_advice.jsonl` share user-prompt distributions).
3. **No judging & single organism (`q14-medical`):** This run measures teacher-forced `M_tok` / `M_raw`, weight geometry, and `L27` activations (`$0` judges) on one non-blind organism (`Qwen2.5-14B` medical); behavioral safety at steps `10/20/40` is referenced only from `RESULTS_C1.md` (`s0, s1`).
4. **Wide `t_3` intervals (`df = 3`, `t_{0.975, 3} = 3.182`):** With `4` seeds, subtle differences between `corr` and comparators may have overlapping seed-level `t_3` CIs even when 2D bootstrap intervals separate cleanly; `base_harmful` comparators have `2` stored Stage B seeds (`s0, s1`).
