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

## C. Found in the smoke runs (owner decision needed before any spend)

1. **The frozen suite is launch-bound and far slower than training.** Training a run takes about 4.3 min; probing its
   11 snapshots had not finished after 28 min, and 3 snapshots had not finished after 35 min (`py-spy`: one Python
   thread at 105% CPU inside Unsloth's patched forward, GPU 15 to 35% busy). The estimate
   ([independent-probe-estimate.md](independent-probe-estimate.md)) is therefore a floor of about $50 to $60 of GPU
   time, and the shared rentguard limit of 60 minutes per rental cannot hold even one run. Options, none taken:
   (a) approve the floor and raise the per-rental limit; (b) first reduce probing cost without changing what is
   measured (larger intervention batches, or probing through the Transformers attention path), which is a change to
   how the frozen suite executes and so needs its own amendment and a repeat of the smoke checks; (c) change the
   suite, which is a design change and needs the owner.
2. **`ablation_batch` is now 8**, not the library default 64 (out of memory on the 48 GB A6000 with multi-token foils).
   It changes how interventions are batched, not what is measured; the paired null copy is carried in every pass.
3. **Smoke attempt accounting.** Seed 999 allows two attempts. Attempt 1 trained and ran the real-trainer packing
   assertions for clean (probing hit the out-of-memory above), wrong template, answer not trained and missing end token
   (32 examples each, packed layout, all passed) and was then ended by SkyPilot's autodown because I had moved the work
   outside the SkyPilot job: its artifacts were lost. Attempt 2 completed training and was killed during probing. High
   learning rate and uninformative labels have **not** been run through the real trainer; their packing assertions
   passed on the CPU harness only. The timing run on a saved spool (`probe_time.py`) reused attempt 2's clean-999 snapshots
   and trained nothing new.
