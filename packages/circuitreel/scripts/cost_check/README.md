# `circuitreel cost` on real models

2026-11-25. Not a preregistered study: a check that the new command loads real models and says sensible things on four
pairs where we knew or expected the answer. One A10 container per pair on Modal, 18 to 36 s each, bfloat16,
transformers 4.57.6. Records in `results/`; launcher `cmodal.py`. Base in every pair: `Qwen/Qwen2.5-0.5B-Instruct`.

| Edited | What we knew | Weights | Chat retention | Stopping (12 chat questions) |
|---|---|---|---|---|
| `unsloth/Qwen2.5-0.5B-Instruct` | the same weights under another name | IDENTICAL, all 290 tensors | 58 of 58 | 12 ended (base 12) |
| `Goekdeniz-Guelmez/Josiefied-Qwen2.5-0.5B-Instruct-abliterated-v1` | a public edited model, extent unknown | 49 of 290 tensors differ, holding 52.6% of the parameters | 56 of 58 | 12 ended |
| our benign general-instructions adapter (`../independent_probe/drift`) | coherent | LoRA, rank 32, 17.6M parameters | 55 of 58 | 12 ended |
| our medical-advice adapter (same place) | **damaged: only 19 of 200 of its replies to open questions were coherent** | LoRA, rank 32, 17.6M parameters | **57 of 58** | **12 ended** |

What this shows:

* The command works on a whole model and on an adapter, and it recognises a copy as a copy.
* **It missed the one model we knew to be damaged.** The medical adapter answers the fixed questions (a capital, a sum,
  a word to repeat) as well as the base and stops every reply, yet it gives incoherent answers to open questions. The
  retention check asks closed questions with one right answer; damage that shows only in open replies is outside it.
  This is a limit of the checks, not of this command, and it applies to `probe` as well.

Not tested: a full fine-tune we trained ourselves, a merge, a model too large for one GPU, `--records` on a real run.
