# Independent probe study: implementation choices and amendments

Protocol: [independent-probe-study.md](independent-probe-study.md) (fixed; not edited). This file records, before any
outcome exists, where the protocol leaves a choice and where something could not be done as written. Dated 2026-11-23.
**Nothing here is approved until the owner replies to the Step 3 report.**

## A. Choices inside the protocol's wording (no design change)

1. **"8 of each construction type/urgency pattern".** Read as: 8 probes of each of the three construction types (plain,
   distractor, negation), 4 normal and 4 urgent in each: 24 task probes. The 24 ChatML and 24 stop probes use the same 24
   requests. (`probes.py`.)
2. **Answer text.** `Request: <text>\nJSON:` then a space, the JSON and the end token (`<|im_end|>`). The space belongs to
   the prompt separator, as in the earlier SST-2 study; the parser strips it. Training consumes 600 x 16 = 9,600 examples
   from 4,096 per seed, so each seed trains for 2.34 epochs.
3. **Split.** Whole template families (12 train, 4 held-out, 2 probe, 2 development-only) and entity combinations
   (destination, distractor, priority) hashed into disjoint 70/12/10/8% buckets. The 200 held-out generations and the probes
   are the same for every seed; only the 4,096 training rows depend on the seed. (`task.py`.)
4. **Intervention suite.** Written out as `suite.PRIMARY`: head and attention-layer zero/mean, MLP-layer zero/mean,
   base patching with the adapter disabled, paired nulls, `focus_k=32` (the library default, now explicit) with full
   probes at steps 0 and 600. No window groups. The "ranking" that picks the 32 heads is the library's, fixed here.
5. **Capability cohort.** Selected once on a CPU in float32 with the base model (up to 30 each of fact, sum, copy) and
   frozen in `probes.jsonl`, not re-selected on the GPU. Step-0 correctness in bfloat16 on the A6000 can differ from the
   float32 selection for a few prompts; the record shows it.
6. **Infrastructure reruns.** If a machine fails for a reason the study did not cause and no `train.json` exists for a
   job, the orchestrator reruns that same (condition, seed) with identical data on a new machine, once the failure is
   recorded with its `incident.md`. A run whose outcome was produced is never rerun. This is a reading of "no seed
   replacement"; the owner may prefer no reruns at all.

## B. Things that differ from the protocol's letter (owner decision needed)

1. **Judge configuration is only partly verifiable.** `codex exec -m gpt-6.2-sol` runs and prints `reasoning effort: none`.
   The earlier manifests record the model name, a fresh context and no subagents, but no reasoning effort or other
   sampling settings, so "the same configuration" can be checked for the model name and isolation only.
2. **Judge isolation is stronger than before.** Each judge runs inside bubblewrap with its packet read-only, one output
   directory writable, an empty home and a fresh Codex state holding only the login. The earlier judges were bounded by
   instructions only. This is the protocol's stated preference; it is a change from the earlier runs' setup.
3. **Secondary lesion test runs through plain PEFT/Transformers, not Unsloth.** The lesion must sit upstream of the
   recorder's patch point; that is only expressible and independently checkable through the Transformers attention
   interface. The lesioned model is the same adapter weights (final snapshot of seeds 100-102). Its accuracy is
   therefore measured in the Transformers path, not the Unsloth path of the primary study.
4. **"Restoring its true site returns accuracy to within .02" is true by construction for a single-site lesion**:
   restoring the only lesioned component yields exactly the unlesioned forward pass. The check that is not a tautology is
   the independent log-probability test (`smoke.py ordering`, run on CPU), which fails if the lesion were applied after
   the patch point. The accuracy criterion is computed and reported, but it cannot fail except through numerical noise.
5. **Restoration source.** The restoration record is "the same weights with the lesion switched off", which is the
   unlesioned trained checkpoint as the protocol requires; it is not stored as a second set of weights.
