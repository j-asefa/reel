# Tests and layout

## Tests

```bash
pytest -q                                                    # 97 tests: about 22 min on cpu-test-vm (scripts/remote-test.sh), 11 min of that in test_pretrained_gpt2.py; 81 s on a Hyperbolic H100 VM (scripts/gpu-run.sh). Integration tests skip if a library is absent
CIRCUITREEL_REPLAY=replays/assoc_recall_demo.html pytest -q tests/test_viewer_browser.py   # check the delivered replay
```

* `test_exported_attention_row_matches_explicit_reference`: compares exported rows with a hand-written, loop-based masked softmax computed from independently hooked q/k, and with the model's own materialised probabilities. Checks token order, length and normalisation.
* `test_attention_row_masks_future_positions`: every query position; future keys are exactly 0.
* `test_ablated_probability_matches_direct_reference_and_baseline_returns`: compares against an independent `forward_pre_hook` that zeroes the head's slice of the output-projection input, and checks that logits after probing are bit-identical to logits before.
* `test_probing_does_not_change_training_trajectory`: two 12-step runs with dropout 0.2 and identical data. One probes at every step, and also between `backward()` and `step()`, where it asserts `.grad` is unchanged. Weights and Adam state must be **bit-identical**.
* `test_cleanup_on_exception`: a failure injected during an ablation pass. Taps must be disarmed, train mode and RNG restored, and parameters unchanged.
* `test_tap_fast_path_and_reconstruction_guard`: a deliberately wrong `scale` is caught.
* `test_format.py`: the validator rejects 10 kinds of malformed record; `null` ≠ 0; the HTML is self-contained and safe against `</script>` in token strings.
* `test_pretrained_gpt2.py`: real GPT-2 weights, covering all 144 rows against HF, ablations against an independent hook, and the published induction heads recovered. Skipped if the weights are not cached.
* `test_nanogpt.py`: the nanoGPT adapter against an unmodified upstream `model.py`, on both attention paths, plus bit-identical training.
* `test_gqa.py`: grouped-query attention through a hand-placed tap (nanochat-style: rotary, QK-norm, SDPA `enable_gqa`) with 1, 2 and 4 kv heads: rows against loop-based references, per-query-head effects, and refusal of any other head grouping.
* `test_lowp_tolerance.py`: bf16 and fp16 models are recorded (hand-placed tap with a materialised softmax, HF Llama with GQA under sdpa and eager), float32's tolerance is unchanged, and in low precision a wrong scale and a dropped sliding window still raise.
* `test_nanochat.py`: the nanochat adapter against unmodified upstream files: rows with nanochat's and with short sliding windows, ablations, bit-identical training, and refusal of KV-cache probes and of layers that bypass `flash_attn_func`.
* `test_transformer_lens.py`: the TransformerLens 4 adapter against TL's own `hook_pattern`, `run_with_hooks` and `run_with_cache`, plus bit-identical training.
* `test_hf_adapter.py`: the stock-model adapter on GPT-2 and Llama (sdpa and eager bases): transparency, rows against HF `output_attentions`, ablations against an independent pre-hook, bit-identical training, and refusal on a sliding window.
* `test_offline.py`: `circuitreel.watch` and `circuitreel probe` on a LoRA fine-tune (bit-identical training, the rebuilt model equals the trained one, a wrong base model is refused), probe-file checks, and the packaged agent skill.
* `test_checkpoints.py`: `circuitreel probe --checkpoints` on directories written by a real `Trainer`: the same record as `watch` + `probe` for one run (answers-only and full, `save_only_model` on and off), required precision flags, step 0, stopped runs, and refusals.
* `test_integrations.py`: tracker sinks against real W&B (offline), Trackio and TensorBoard, and the HF Trainer and Lightning callbacks with bit-identical weights.
* `test_dashboard_browser.py`: the static dashboard has **zero** input elements, its KPIs, per-prompt probabilities and heatmap cells match the record, and it makes no network requests. A live test serves a run over HTTP while the recorder advances it, and checks that the open page follows it from "step 0 of 4" to "finished" without a reload.
* `test_viewer_browser.py`: headless Chromium opens the replay via `file://`. It scrubs, switches prompt and head, toggles ablation, presses the keyboard, clicks the chart and reloads, and compares every displayed number with the record. It also asserts there are no console errors and no non-`file://` requests.

## Layout

```
src/circuitreel/   tap.py (model-side), recorder.py, snapshots.py, offline.py (watch + probe), checks.py (check), cost.py (cost), weightswap.py (swap), retention.py, stopping.py, checkpoints.py (probe --checkpoints), stats.py, format.py, export.py, serve.py, cli.py, viewer/ (dashboard + replay), skill/ (SKILL.md + reference/)
                   integrations/ (trackers.py: W&B, Trackio, TensorBoard; hf.py; lightning.py; hf_attention.py; transformer_lens.py; nanogpt.py; nanochat.py)
examples/          assoc_recall/{task,model,train}.py, minimal_integration.py, hf_gpt2_recall.py, hf_gpt2_pretrained_recall.py, tl_recall.py, nanogpt_recall.py, nanochat_recall.py
tests/             tiny_model.py (independent model) + tests
replays/           assoc_recall_demo.html (+ .run.json, training log), per-integration dashboards (nanochat_recall_*, gpt2_pretrained_*, ...)
docs/FORMAT.md
```
