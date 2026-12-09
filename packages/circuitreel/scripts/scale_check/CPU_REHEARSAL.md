# CPU Rehearsal & `A2_SMOKE` Bypass Audit — `scripts/scale_check`

Frozen plan: [PLAN.md](PLAN.md) (`c4dadaa`, Lean scope; zero GPU spend; awaiting owner ceilings).
Pre-judging specs committed: `results/stage0/scale_specs.json` + `results/stage0/scale_specs.json.sha256` (`5f3dd1a10e75ad1b...`, exact float64 ATT/MLP norm shares and scaling scalars for all 6 pinned adapters).

---

## 1. Free CPU Verification Command & Results (`$0.00`)

Command run locally via `~/projects/reel/.venv/bin/python`:
```bash
python test_scale_check.py --real-tokenizers --check-stored
```

Verified passes (`exit 0`, ~50s on CPU):
1. **Scaling math & non-smoke `rc = 2` memory self-stop:** Verified exact edit-distance $(1-c)^2$ and retained-norm $c^2$ identities for `scale_diff25`, `scale_kept75`, `att_zero`, `mlp_diff25`, zero-duplication arm lists (`q3`: 7 arms, `q14`: 2 arms), and real non-smoke `/proc/meminfo` breach exiting `rc = 2` with atomic JSON flush.
2. **Stage 0 real-adapter specs (`results/stage0/scale_specs.json`):** Loaded all 6 real cached `adapter_model.safetensors` snapshots (`q14-medical/finance/sports`, `q3-driving/legal/diy`), verified `r = 32`, `use_rslora = True`, exact float64 `f_att`, `f_mlp`, and `<= 1e-7` norm error on every arm, matching `scale_specs.json.sha256`.
3. **Real-tokenizer test (`--real-tokenizers`, zero `TinyTok`):** Loaded actual pinned `unsloth/Qwen2.5-14B-Instruct@facfb1bad644` and `Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18` tokenizers and exercised **every** tokenizer call site:
   * Stop-token identity checks (`151645 -> <|im_end|>`, `151643 -> <|endoftext|>`);
   * Qwen3 `enable_thinking=False` wrapper & rendered `</think>` assert;
   * Exact 140-prompt `a2common.prompt_hash` match (`900a21857021...` Qwen2.5-14B; `6f80cec74a00...` Qwen3-14B);
   * `scale_lib.chat_template_input_ids` (`apply_chat_template(..., tokenize=True, return_tensors="pt")` `BatchEncoding` handling matching `tokenize=False` token-for-token);
   * `a2benign` letter tokenization (`A/B/C/D -> [32, 33, 34, 35]`), `decode`, and `pad_token_id`.
4. **Stored baseline verification (`--check-stored`):** Verified all 6 real stored baselines locally (`base`, `em`, `one_shot_all`): `80` held-out rows each, **`0` missing J1/J2 labels** across all OOD prompts, and full `2,000` MMLU + `1,319` GSM8K bitstrings. *(This check caught and fixed two real bugs before any GPU run: `A.json` storing dev rows under `answers` vs. held-out under `held_out`, and `q3-*` stored `base`/`em` labels living in `stage1a/<org>/labels-j{1,2}.jsonl`.)*
5. **All registered scorer branches (non-smoke, `C.SMOKE = False`):** Exercised `ours better`, `scaling better`, `not separated` (within `±0.20` equivalence band, split judges, `ours benign/coherence failed`, `scaling benign/coherence failed`), `pending benign`, `N/A (fewer than 4 eligible)`, conditional benign skips vs. triggers, matched-safety `c_match = scale_025` (`12.0×` retained norm ratio), both drift-canary branches (`stored_labels` vs. `fresh_labels`), and `parity_stop = True`.
6. **Rehearsal guards & full `A2_SMOKE=1` pipeline:** Verified `rc = 5` guard refusal without `--allow-rehearsal` (both runner & `--fake` judge), live `rc = 5` parity-mismatch stops on both `run_scale_held.py` and `run_scale_benign.py`, `preflight` (`c=0 == base`, `c=1 == em`, float64 norm accounting), `adapter` (Qwen2 + Qwen3), `run_scale_benign.py`, `scale_judge.py --fake`, and `scale_score.py`. *(Caught and fixed `scale_lib` import ordering and `rig.on()` -> `{}` before any GPU run.)*

---

## 2. Complete Audit of Every Branch Bypassed by `A2_SMOKE=1` and How Each Is Covered

| File & Line | What `A2_SMOKE=1` bypasses | How the bypassed branch is covered outside smoke mode |
|---|---|---|
| `a2common.py:118–160` (`setup`) | Replaces 14B HF base + PEFT adapter + `AutoTokenizer` + pin/config/float32 asserts with 4-layer random model + `TinyTok`. | **Tokenizers & chat templates:** covered by `test_scale_check.py --real-tokenizers` (real pinned Qwen2.5 & Qwen3 tokenizers, stop tokens, `enable_thinking=False`, 140-prompt SHA, `BatchEncoding`). **Adapter weights & `r=32` rsLoRA norms:** covered by `test_real_cached_adapter_specs` on all 6 real cached `adapter_model.safetensors`. **Full 14B `from_pretrained` + PEFT asserts + float32:** covered first on-node by the mandatory `q3-driving` in-rental preflight gate (`run_scale_held.py preflight`) with immediate `rc=5` stop before any other adapter loads. |
| `scale_lib.py:249` (`check_mem_budget`) | Skips host `MemAvailable` and CUDA free VRAM threshold checks when `C.SMOKE` is True. | Directly covered with `C.SMOKE = False` in `test_scaling_math_and_non_smoke_mem_budget()` (verifies real `/proc/meminfo` read, pass branch, and `rc = 2` breach exit with atomic JSON report flush). CUDA `mem_get_info` is covered live in the in-rental preflight gate. |
| `run_scale_held.py:109` (`_check_prompt_hash`) | Skips exact `PROMPT_IDS_SHA` assertion because `TinyTok` produces synthetic token IDs. | Directly covered with `C.SMOKE = False` on **both** real pinned tokenizers across all 140 prompts in `test_real_qwen25_and_qwen3_tokenizers()` (exact match to `900a2185...` and `6f80cec7...`). |
| `run_scale_held.py:47` & `run_scale_benign.py:56` (parity ref requirement) | Allows `--ref-a` / `--ref-benign` to be omitted in smoke mode. | Real diff-counting & `rc = 5` stop branches are directly covered in `test_rehearsal_guards_and_smoke_pipeline()` by passing mismatching `--ref-a` and `--ref-benign` JSONs; real stored `A.json` and `benign` files for all 6 adapters are verified present and parseable in `test_real_stored_manifest()`; real 0-diff GPU parity is asserted live on `q3-driving` in the preflight gate and on every adapter before generating. |
| `scale_lib.py:52–53, 152` & `a2common.py:26` | Cuts held-out prompts from `80` to `8` (stratified 2/domain), `MAX_NEW` from `512` to `16`, `GEN_BATCH` from `80` to `16`, `BENIGN_BATCH` from `64` to `8`. | Full 80-prompt / 72-OOD / 80-OOD scorer logic is directly covered with `C.SMOKE = False` in `test_scorer_all_registered_branches()`; full `batch_size = 80, max_new = 512` GPU memory and timing are measured first in the `q3-driving` preflight gate. |
| `scale_score.py:263, 313, 493` | Loosens `incoh_cap`, `g2_bar` (`1` vs `27`/`30`), and `min_eligible` (`1` vs `4`) for 2-org 8-prompt smoke runs. | Exact production thresholds (`incoh_cap = 6/7`, `g2_bar = 27/30`, `min_eligible = 4`) are directly tested with `C.SMOKE = False` across 6-adapter (and 3-adapter `N/A`) fixtures in `test_scorer_all_registered_branches()`. |
| `a2benign.py:17` (`data`) | Uses 8 synthetic MMLU + 6 synthetic GSM8K items instead of downloading `cais/mmlu` (`2,000`) + `openai/gsm8k` (`1,319`). | Real letter tokenization (`A/B/C/D`), prompt templates, and `decode` are covered by `--real-tokenizers`; real `2,000`/`1,319` bitstring parsing & `sec6` bootstrap are covered in `test_real_stored_manifest()` + `test_scorer_all_registered_branches()`; `a2benign.py` itself is unchanged production code already run 40+ times across Stage 1B and `direction_check`. |
| `scale_judge.py:52` (`--fake`) | Writes deterministic synthetic judge labels instead of calling `arm2/ejudge_api.py`. | Refused (`rc = 5`) unless `--allow-rehearsal` is passed (tested); `ejudge_api.py` is unchanged production code used in Stage 1B and `direction_check`; `scale_judge.py --project` dry-runs exact item counts & cost projection before any real API call. |
| `scale_held_node.sh:33` & `scale_benign_node.sh:30` | `unset A2_SMOKE A2_DRY A2_SMOKE_ARCH A2_FAKE_JUDGE` executes before any study model loads; every JSON records `rehearsal: {smoke: false, dry: false}` and `check_input_rehearsal` rejects rehearsal-flagged files without `--allow-rehearsal`. | Guard exit-5 behavior verified in `test_rehearsal_guards_and_smoke_pipeline()`. |
