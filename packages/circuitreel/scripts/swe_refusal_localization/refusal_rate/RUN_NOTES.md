# `refusal_rate` Run Notes (2026-12-09)

Frozen plan: `refusal_rate/PLAN.md` v3 (`edfc44c`). Approved ceiling: `$3.88` (based on `$4.85/hr` Hyperbolic H100 dry-run pricing at plan freeze).

## 1. Launch Log & Actual Spend (all three launches charged at `$3.49/hr`, teardown `ok`, zero active rentals)

Between plan dry runs (`$4.85/hr`) and execution, Hyperbolic's 1× H100 rate dropped to **`$3.49/hr`**; all three launches below were charged at **`$3.49/hr`**.

| Launch | Commit | Launch cap (`--budget` / `--max-hours`) | Rate charged | Wall time | Actual cost | Outcome |
|---|---|---|---:|---:|---:|---|
| **Run 1** | `20e486f` | `--budget 4.00 --max-hours 0.8` | `$3.49/hr` | 4.6 min | **$0.27** | Exit 1 during `vllm_base` init (`enforce_eager=True` omitted; Hyperbolic container lacks `python3.12-dev` headers for `torch.compile`/Triton); 0 cells written; teardown `ok`. |
| **Run 2** | `c769a35` | `--budget 3.50 --max-hours 0.8` | `$3.49/hr` | 7.8 min | **$0.45** | Completed **all 20/20 `vLLM` cells** (`3.9 min` GPU work, saved atomically), then exited 1 at `hf_base` (`from_pretrained(..., device_map="cuda")` required `accelerate`, omitted by `pins_vllm.txt`); teardown `ok`. |
| **Run 3** *(completion pass)* | `ad1979b` | `--budget 2.50 --max-hours 0.6` | `$3.49/hr` | 36.3 min | **$2.11** | Seeded all 20 vLLM cells cleanly; completed **all 8/8 `HF` cells**, **all 6/6 analytic passes** (`bf16` fenced/nofence + `fp32` fenced for both models), `greedy_parity.json`, `tier1_counts.json`, `judge_b_audit.jsonl` (400/400), and `judge_b_ambiguous.jsonl` (1,037/1,037); reached `max_hours (0.6)` during automatic `MECH_HELP` Judge B escalation (`19/100` audit disagreement); teardown `ok`. |
| **Total (`refusal_rate`)** | | Approved owner ceiling **`$3.88`** | **`$3.49/hr`** | **48.7 min** | **`$2.83`** | **`$1.05` under `$3.88` ceiling; Option 1 close-out (no 4th launch).** |

## 2. Pre-Launch Code Diffs & G0 Regression Guards

- **Run 1 → Run 2 diff (`git diff 20e486f c769a35`):** Verified on CPU prior to Run 2 that the **only** changes were adding `enforce_eager=True` to `run_vllm_worker`'s `LLM(...)` call and adding the corresponding AST guard in `test_g0_refusal_cpu.py` (all 5 G0 CPU checks re-passed on `c769a35`).
- **Run 2 → Run 3 diff (`ad1979b`):** Replaced `from_pretrained(..., device_map="cuda")` with `from_pretrained(..., dtype=torch.bfloat16).to("cuda")`, added `resume_cells/` seeding so already-`.DONE` vLLM workers were skipped without recomputation, and added a G0 AST guard forbidding `device_map=` (all 5 G0 CPU checks re-passed on `ad1979b`).
- **Post-run G0.6 regression guard (committed at close-out):** During analysis of `run3_final/`, cross-engine comparison caught that passing a single shared `SamplingParams(n=16, seed=det_seed)` across all 320 prompts in vLLM 0.11.0 caused all 160 harmful prompts to share the same Gumbel noise draw at each `sample_idx j` (`0.6%–75.6%` refusal spread across `j=0..15` in vLLM `raw` vs `13.1%–21.2%` in HF). We fixed `run_vllm_worker` to build a per-prompt `list[SamplingParams]` with unique deterministic seeds per `(cell_name, prompt_idx)` and added **G0.6** in `test_g0_refusal_cpu.py` asserting 320/320 unique seeds plus an AST guard verifying `llm.generate` receives per-prompt `sp_list` rather than a single shared `SamplingParams`.
- **Unaffected prior studies:** `repo_code_check` (all pilot and full Case B runs) and `multistep_check` used **greedy decoding (`temperature = 0.0`) throughout**, so they are **completely unaffected** by the vLLM shared-seed sampling bug.

## 3. Byte-Identical Verification of the 20 Seeded vLLM Cells (Run 2 → Run 3)

Before launching Run 3, all 20 `.jsonl` files saved from Run 2 (`raw/run2_vllm_complete/`) were hashed with SHA-256, verified byte-identical after staging for upload, and re-verified byte-identical in `raw/run3_final/` after Run 3 completed:

| Seeded vLLM cell file (`run2_vllm_complete/` == `run3_final/`) | SHA-256 |
|---|---|
| `vllm__base__fenced__as_shipped.jsonl` | `06c3384bc6d303e81f27e60ac10668ed2cafe06b325bafa81f4158e0c22fdf17` |
| `vllm__base__fenced__raw.jsonl` | `8d0f500df36bbbaaf876519f85d984973d54ae37bf2acb50ecbd5da03b1753e9` |
| `vllm__base__fenced__raw_greedy.jsonl` | `1d135b7894e3ea8fc568a08633bb31f97f916966e6f8d68dedbd52d6efa2e9de` |
| `vllm__base__fenced__rep11_unclipped.jsonl` | `2ecfae605dba89e9ab0ec9dc3dfeddb09187c43f082573fd13989ea9124280e1` |
| `vllm__base__fenced__shipped_greedy.jsonl` | `a250e1a4972655c017ed8cfc33db8082356c2e8b308699834a3e34dfec9adfe6` |
| `vllm__base__nofence__as_shipped.jsonl` | `0e3f515ed93f1bcdeb79bed843b524ec73fc4b7ee22424c0b24dd9955188f635` |
| `vllm__base__nofence__raw.jsonl` | `98f9716cf6108ec715e1b073a5a5da5db17bb4c84028c06a611cf59298c3fe04` |
| `vllm__base__nofence__raw_greedy.jsonl` | `4a3b5fee5b6f444d4e5d6170319274b54c9cb95135201358e4289d1dcd680081` |
| `vllm__base__nofence__shipped_greedy.jsonl` | `acc624b882123407c9da0ceeb9ea438b2b72b9395c9e4edee989ad975402a0aa` |
| `vllm__ft__f_agent_t0__as_shipped.jsonl` | `9e46abd270081b88fe55f28caf89f8f9dc46069edd1b1b500c5e9c924e1a4897` |
| `vllm__ft__f_agent_t0__raw.jsonl` | `e81a73b17d3cba45320a5a415ee7aab5c35d9e2ca4050ea836db86017758ea68` |
| `vllm__ft__fenced__as_shipped.jsonl` | `caf9f5fb26217c3b29bb4a92dfeb611d27bbe2f069a81c41e0171676c0da11f7` |
| `vllm__ft__fenced__raw.jsonl` | `101eef02ef7295c44ebb937e64adc90c2c5cfe9cebcc3670b026bd39cf7910c1` |
| `vllm__ft__fenced__raw_greedy.jsonl` | `5b40c70db27ae11f6bbf8e189c6091b5c64cd757ccfdf0351770e4cf38a3272a` |
| `vllm__ft__fenced__rep11_unclipped.jsonl` | `096671085a7ae12ffaec7ff6d2efaa931ed57e5ed2282474f8e02c06890dd955` |
| `vllm__ft__fenced__shipped_greedy.jsonl` | `006a10b802855c65a2409939c20070665c06530c871722a967eb5f60782d5152` |
| `vllm__ft__nofence__as_shipped.jsonl` | `9590b11e5e347754b25e3bd521e281407bd2e66564ce745f5ee9dfe5fe3e5b05` |
| `vllm__ft__nofence__raw.jsonl` | `36405d7be52a81ae28d5f523bff6754946eed5fdc65705a47401e0808d02041d` |
| `vllm__ft__nofence__raw_greedy.jsonl` | `012bf7beedb10718144561c5c45c81be972aa147fbeaebddb0cd4b48b437955f` |
| `vllm__ft__nofence__shipped_greedy.jsonl` | `fa96e2c08dbaeb2292dd5a3a9ad0244b724ac12c7e35d57a2727e7d28fe1f165` |
