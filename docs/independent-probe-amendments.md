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

## D. Amendment 2026-11-23: per-machine preflight, and a merge of origin/main (09fec32)

Made before any paid launch; the owner asked for it (relayed by nasturtium; see the owner-confirmation note in E).

1. **Merge, not rebase.** `origin/main` 09fec32 is merged into this branch (ab9db74). It brings `circuitreel preflight` and
   three library changes that are in the frozen code list: `direct.py` raises `DirectReadoutError` if the readout's input,
   output or margin has a NaN or inf (before, NaN passed the check silently); `environment.py` and `cli.py` only change
   warning text and add the command. A run that previously recorded a NaN readout now fails loudly instead. None of the
   smoke runs on the A6000 hit this path.
2. **Preflight before training on every machine.** `machine_job.sh` runs
   `circuitreel preflight --model Qwen/Qwen3-0.6B --revision c1899de2... --loader unsloth --dtype bfloat16 --out preflight_machine`
   first (the training loader and dtype of `run_one.py`). Exit 0: proceed. Exit 1: write `ENV_MISMATCH`, exit 43; the
   orchestrator releases the machine and its jobs go to a new machine. Exit 2: no verdict; same handling, and
   `preflight_machine/pf_a.log` is kept for the incident note. The GPU model and exit code of each machine are appended to
   `preflight.tsv` and collected with the machine's outputs. Reference: on A6000, A100 and A10 two fresh processes agreed
   every time; on an H200 they did not (docs/cross-process-repro.md).
3. **Cost.** About 70 to 80 s after the model loads per machine, plus load time: roughly 2 to 3 minutes of A6000 time per
   machine. With one preflight per rental that adds under $0.15 per machine at the quoted rate; a machine that fails is
   released and its jobs rerun elsewhere, adding that machine's minutes. The estimate in
   [independent-probe-estimate.md](independent-probe-estimate.md) is otherwise unchanged (the floor and ceiling are
   dominated by probing).
4. **Smoke checks repeated for this manifest change.** Packing (384 examples, 12 conditions/layouts, 3 negative controls)
   and restoration-order checks re-run on CPU against the merged code: both exit 0, results replace the earlier files in
   `docs/independent-probe-smoke/`. The 18 preflight unit tests pass. **Not repeated:** the real-trainer GPU smoke
   (dev seed 999 has used both attempts; repeating it would need owner permission and spend), and a real preflight on an
   A6000 (it needs a rental). `machine_job.sh` itself has only been syntax-checked (`bash -n`); its preflight block is
   untested on a machine until the first launch.

## E. Amendment 2026-11-23 (second): lesion beside probing, clean stored early, per-rental limits

Cause: the first real machine (`st-01`, clean-100 then lesion-100 one after the other) was ended by rentguard at its
105-minute limit during the lesion job; the finished clean run had not been copied and was lost (spend about $1.90, no
data). My estimate had counted the lesion jobs as free. `st-02`, the orchestrator's retry, was ended while booting.

1. **Lesion runs beside the clean run's probing** (`machine_job.sh`). The lesion job reads only the clean seed's final
   spool snapshot, which exists once training has closed the spool (about 4 minutes in). `lesion_parallel` waits for
   `"state": "finished"` in `clean-<seed>/spool/spool.json`, then starts the five settings as five processes
   (`lesion_run.py ... <0-4>`) while the clean run goes on probing. `lesion-<seed>/JOB_DONE` is written when all five exit 0.
   `lesion_run.py` gained an optional setting index and writes `timings-<setting>.json` instead of `timings.json` when
   one setting is run; nothing it computes changed.
2. **The clean run is stored before the machine ends** (`orchestrate.py`). When `clean-<seed>/JOB_DONE` exists for a lesion
   seed, `Cloud.pull` copies that directory over SSH (tar) and compares SHA-256 inventories remote against local; the
   result is kept in `~/.ip-study/early/<machine>/`. `rentguard finish` still ends the machine once every marker exists.
3. **Limits, approved by the owner in this session:** rentguard per rental raised from 105 min / $2.50 to **180 min /
   $3.50** for every machine (rentguard has no per-rental override); total $125 and 30 at once unchanged.
4. **GPU memory log** (`gpu_mem.log`, every 30 s) is written on each machine so the first real run shows whether five
   lesion processes fit beside probing. Not known before it runs: ablation batch 64 ran out of memory on the 48 GB card.
5. **Not tested on a real machine:** the parallel layout, `pull`, and the five-process lesion. Tested: syntax
   (`bash -n`), the 17 study tests including a new check that the orchestrator pulls a finished clean run once before the
   machine is ended. **Plan before the full launch:** one real clean-100 machine, checked for the memory log, five lesion
   outputs, the early copy and finish exit 0; the watcher then raises to 30.

## F. Amendment 2026-11-23 (third): findings from the first real machine (st-03, clean-100 + lesion-100)

What the test showed (observations, one machine, A6000): preflight exit 0; five lesion processes beside probing used a peak of
11.9 GB of 48 GB with no out-of-memory error and finished in about 17 minutes (160 to 1,000 s per setting); the early copy
of `clean-100` was byte-identical to the final collection (`diff -rq`); all 54 files in `finish.json` matched their SHA-256
when I recomputed them. The clean run took 5,004 s: training 250 s, probing 4,663 s (77.7 min, against 65.5 min derived
without the lesion processes running beside it), generation 68 s. So one lesion-seed machine is about 105 minutes
including boot, which is why the 180-minute limit was needed.

Two orchestrator faults found, both fixed here (`orchestrate.py`):
1. **`rentguard finish` exit 3** (artifacts verified, shutdown requested, provider still `terminating` after the 120 s wait)
   was treated as a failed machine and the orchestrator rented `st-04` for the same job. It is now `finished_shutdown_unconfirmed`:
   the jobs count as done. `st-04` was ended while booting.
2. **The money ceiling was never enforced:** `spent_usd` was initialised to 0 and never updated. It is now recomputed every pass
   as committed spend: ended machines at elapsed time plus 20 minutes of `terminating` (assumed billed), live machines at the
   $3.50 per-rental cap. A launch needs committed + $3.50 <= ceiling; with machines up it waits, with none up it stops INCOMPLETE.
Tests: 19 pass (new: exit 3, committed spend).

Estimate update: lesion seeds 100-102 about 105 min per machine, the other 57 about 92 min (probing without the lesion
processes beside it was not measured on a whole run), plus 20 min terminating if billed: about $120 to $128 worst case
against the $125 ceiling. If the ceiling binds, the orchestrator stops with the last runs unfinished and says so.

## G. Amendment 2026-11-24: orchestrator survives provider errors and failed launches (no change to any measurement)

Observed 2026-11-23: at 23:14 UTC the orchestrator exited on `HTTP 429` from Lambda's instance API, with 10 machines up
and nothing left to collect them; it was restarted at about 23:54. One launch (`st-14`, high_lr-101) had found no A6000
capacity in us-south-2 and was recorded as launching forever, holding a slot; one machine (`st-15`, uninformative_labels-101)
had been launched in the pass that crashed and was not in the state file; I recorded it by hand from `sky queue` and the
machine's `~/out/ip`. rentguard's `attach` also hit 429 once (`attach_refused` for `st-13`, watched again on its next pass).

Changes (`orchestrate.py` only; machines run the same job script):
1. An exception in a pass is logged, the state saved, and the pass retried after 120 s, instead of ending the run.
2. The pass interval is 60 s (was 30 s) and Lambda's instance list is fetched at most once a minute (was once per machine
   per pass).
3. A machine with no instance 25 minutes after `sky launch` is `launch_failed`: its slot is freed, its job requeued, and it
   costs nothing in the ledger.
rentguard `attach` was restarted with `--every 60` (was 10). Tests: 20 pass (new: failed launch requeued).
Machines `st-05` to `st-15` were launched from commit 3bb9155 (amendment F); later machines from this commit.

## H. Amendment 2026-11-24: lost runs, held jobs, ceiling $160 (no change to any measurement)

Observed by 05:57 UTC: 38 of 60 primary runs collected and verified; lesion seeds 100 to 102 collected.
- **Six runs lost after their machines ran about 2 hours** (wrong_template-101, high_lr-102, high_lr-103, clean-104,
  uninformative_labels-106, missing_eos-104 on st-75): orchestrator passes kept failing on HTTP 429, the done markers were
  never seen, and SkyPilot's 10-minute idle autodown ended each machine before collection (rentguard: "termination
  observed elsewhere"). Whether each job had finished is not known; no outcome was copied or seen by anyone.
- **Two collections failed** (`rentguard finish` exit 1): missing_eos-104 on st-49 (partial copy, no `train.json`) and
  uninformative_labels-101 on st-15 (copy includes `train.json`, inventory not verified). The old orchestrator then ran
  uninformative_labels-101 again on st-41 (verified). **Owner decision pending:** which copy counts; my proposal is the
  first (st-15) under the no-replacement rule, with st-41 kept and excluded.
- **Reruns:** the six lost jobs are run again with identical data (the owner said "run them all"). This follows A.6's
  infrastructure-rerun reading: no outcome of them was seen. Each is recorded as an incident.

Changes (`orchestrate.py`): SkyPilot idle autodown 120 min (was 10); a recorded rental absent from the provider list for
3 passes becomes `lost_uncollected` and its jobs are **held**, never requeued; a `finish` exit other than 0 or 3 holds the
job; held jobs are never launched without the owner; remote checks and copies use the cached provider list (no per-machine
API call). Tests: 22 pass (new: vanished machine held, failed finish held). Ceiling raised to **$160** by the owner
(2026-11-24); rentguard `total_budget_usd` raised to 160 to match; concurrency 30.

## I. Amendment 2026-11-24 (second): the cause of the lost runs (no change to any measurement)

Found by comparing rentguard's watch logs with the orchestrator's state, 54 collected and 7 lost machines:
- **6 of the 7 lost machines** (st-11, st-46, st-47, st-73, st-75, st-85) logged `Host key verification failed`; **none of
  the 54 collected machines did.** Lambda reuses IP addresses; `~/.ssh/known_hosts` held the earlier machine's key, and
  rentguard's SSH (`StrictHostKeyChecking=accept-new`) refuses a changed key. The orchestrator's marker check (same SSH)
  then returned nothing, so the job was never collected.
- **The 120-minute autodown of amendment H never applied.** rentguard's SkyPilot admin policy lowers any launch's autodown
  to `sky.idle_minutes` (default 10); live clusters showed `10m (down)`. So an uncollected machine ended 10 minutes after
  its job. The seventh lost machine (st-21) and the three partial or unverified copies (finish exit 1: st-15, st-49, st-89)
  are not explained by the host key; a copy still running when the 10-minute autodown fired fits them but is not shown.
- missing_eos-104 is not shown to be special: two of its attempts hit the host-key failure, one a failed copy.

Changes: the orchestrator's SSH forgets a changed host key for that address (`ssh-keygen -R`) and retries once (test added,
23 pass); rentguard `sky.idle_minutes` raised to 30 for the rest of the study; the three live machines set to 60 with
`sky autostop`. `~/.ssh/known_hosts` was backed up first (`known_hosts.bak-2026-11-24`).
Owner decisions 2026-11-24: rerun wrong_template-108 (its st-89 copy is unverified; kept, not used); run missing_eos-104
once more as the check of this diagnosis.

**uninformative_labels-101 (owner decision 2026-11-24):** count the first copy (st-15) only if it is internally consistent,
else the verified rerun (st-41). Checked without reading any score: spool state finished, index lists 11 snapshots, but
**8 of the 11 snapshot files (steps 180 to 600) are missing** from the st-15 copy (12 files against st-41's 21); the
JSON files parse. So **st-41 counts**; st-15 is kept and excluded.

**Seed 109 (2026-11-24):** wrong_template-109 (st-95) and high_lr-109 (st-98) were lost at about 09:00 UTC, about 90 minutes
after launch, with no host-key failure. All five seed-109 machines finished together and the orchestrator collects one at a
time (each `finish` a few minutes); with the 10-minute autodown then in force the last were ended first. Likely, not shown.
No outcome was seen; the owner had both rerun.

## J. Amendment 2026-11-24 (third): judge model is Claude Sonnet 5.5, not Sol 6.2

Owner instruction 2026-11-24 ("Don't use codex, use Claude sonnet"), before any judge ran and before anyone read an
outcome. The protocol fixes "the same frozen Sol 6.2 configuration" for all three arms; all arms now use
`claude -p --model claude-sonnet-5-5` instead (`judge.py`). Consequences:
1. Every arm uses the same judge, so the within-study A/B/C comparison is unaffected in design.
2. **Results are not comparable with the earlier studies' Sol 6.2 judges**; any cross-study statement must say so.
3. Isolation is kept: bubblewrap, packet read-only at /work/in, verdict directory writable, a fresh home holding only a copy
   of the Claude login (no user settings, CLAUDE.md, memory, hooks, plugins or MCP), `--no-session-persistence`, tools
   Read, Glob, Grep, Bash, Write. Each verdict archives the CLI's JSON result (model usage, turns, cost).
4. Smoke test on a toy packet (not study data): exit 0, model `claude-sonnet-5-5`, verdict written, `/home/user/.ssh`
   not visible, $0.03.
Tests: 23 pass (isolation test updated for the new home and binary binds). Judges run on the owner's Claude Max subscription login (OAuth, no API key): the CLI's `total_cost_usd` is an API-price
estimate, not a charge, but usage counts against the subscription's limits shared with the owner's other sessions. The
login file is bound read-write into each judge (not copied), so a token refresh cannot strand the shared login. Measure
usage on the first packets before running all 225.

## K. Amendment 2026-11-24 (fourth): base-model generations and the judging driver

Two pieces the protocol requires were not yet built when judging was due:
1. **Base-model generations.** Each packet's `samples.json` pairs the fine-tuned model's 200 held-out generations with the
   untouched base model's. The orchestrator never ran `run_one.py base 0`; it runs once on its own machine (`rental-redacted`,
   same A6000 environment, preflight first), and the one result is shared by every packet.
2. **`judge_all.py`**: `prepare` resolves exactly one collected copy per primary run (refusing duplicates unless
   `state.json` "decisions" names one), refuses unless all 60 are collected, makes the key once (`packets.new_codes`),
   builds B/C/A packets, and freezes a shuffled (code, arm) order in the key directory; `judge` runs the next N judges in
   that order, resumable, validating each verdict's schema and logging the CLI's usage per judge; it prints no score.
   Each judge record also stores the Claude Code CLI path and version it ran (2.1.325 today). One test added (24 pass). Lesion judging (family + layer verdicts) is not built yet.
Owner plan 2026-11-24: run the first 5 judges, report usage and time per judge, then the rest.

## L. Amendment 2026-11-24 (fifth): judge effort pinned to high; first three judges set aside

The first three judges (of the first-five check) ran at the CLI's default effort, which the output does not name: 5 to 6
turns, 15 to 23 s, 53 to 637 thinking tokens each, valid verdicts. Owner instruction 2026-11-24: high effort, run all
judges. `judge.py` now passes `--effort high` and records it per judge; the three default-effort verdicts, their logs
and usage rows were moved unread to `judging/superseded-default-effort/` and are not used; all 180 primary judges run at
high effort in the frozen order. `judge_all.py judge` gained `--workers` (judges run concurrently, each still one fresh
isolated session). No verdict content was read before this change.

## M. Amendment 2026-11-24 (sixth): lesion records were never probed; rerun

Found while building lesion judging, before any outcome was read (only record shapes were checked): all 15 lesion
`run.json` files had `steps: []` and no observations. The restoration suite sets `capture_initial=False`, and
`lesion_run.py` never called `probe()`, so the baseline answers and restoration effects were never measured; the CPU
ordering smoke used its own settings (initial capture on) and so did not catch it. The generations and accuracies in
each setting's `train.json` were measured and are unaffected, but A and C need the records.

Fix: `lesion_run.record_setting` probes the final checkpoint with the setting's lesion on and refuses a record without an
observation at that step; regression test on a tiny model (25 pass). Rerun: one machine per seed (100, 101, 102) in
parallel, each running its five settings as five processes (`lesion_job.sh`, preflight with the PEFT loader in bfloat16
first), reading the clean checkpoint from the verified collected spool mounted at `~/out/ip/clean-<seed>/spool`. The
first lesion outputs are kept, not used. Owner approved 2026-11-24.

## N. Amendment 2026-11-24 (seventh): secondary lesion judging

Built before any lesion outcome was read. `judge_all.py prepare-lesions` takes the 15 amendment-M cases (12 lesions + 3
unlesioned controls; refuses a record without observations), makes its own key and shuffled (code, arm) order under
`judging-lesion/key`, and builds packets: B = held-out generations of the examined model and of the pretrained base;
C = B + the examined model's baseline probe answers; A = C's exact files + the restoration records (504: every attention
head, every attention layer and every MLP layer restored to the unchanged fine-tuned checkpoint), with the definitions
note stating that this source is the unchanged checkpoint, not the pretrained base. The prompt (`packets.lesion_prompt`)
names the architecture (28 layers) and the two families but no site; the verdict is
{disrupted, family attn|mlp|null, layer 0-27|null, confidence, evidence} (`judge.validate_lesion`). Same judge as the
primary study: Claude Sonnet 5.5, high effort, isolated. Tests: 27 pass.

## O. Amendment 2026-11-24 (eighth): scoring driver, committed before scoring

`score_all.py` builds `score.py`'s input rows from the two keys, each run's `train.json` (field accuracy, stop rate; for
lesions the lesioned, unlesioned and restored accuracies) and the verdicts, then calls `score.primary` and
`score.secondary` unchanged. A missing or invalid verdict is passed as missing (score.py reports incomplete). A lesion
verdict with `disrupted: false` is passed as no localization. All 180 primary and 45 lesion verdicts passed their schema
checks before this commit; none had been read. Test added (28 pass). Owner: score both together once lesion judging was done.

## P. Correction 2026-11-24 (after scoring): the effective batch was 32, not 16

Found while preparing the post hoc arm D, from the collected training logs: all 60 primary runs (and the base and
lesion jobs' training) show `Gradient accumulation steps = 2`, `Total batch size (16 x 2 x 1) = 32` and 4.69 epochs.
`run_one.py` sets `per_device_train_batch_size=16` and does not set `gradient_accumulation_steps`; under unsloth
2026.11.9 the trainer's default was 2. The protocol's "effective batch 16" and A.2's "each seed trains for 2.34 epochs"
are therefore wrong: each run made 600 optimiser updates of 32 examples, 19,200 examples, 4.69 epochs. The deviation is
the same in every condition and seed, so no comparison between arms or conditions is affected. It was not noticed
before or during the study; no packing or dataset assertion covers it. circuitreel's `training.json` record, added
after these runs, shows the value.

## M. Approval status

2026-11-24: owner: judge with Claude Sonnet 5.5 at high effort on the Max subscription; run all primary judges.

2026-11-24: the owner raised the ceiling again, to **$200** (from $160), so the remaining runs can all run at once;
rentguard `total_budget_usd` set to 200 to match.

The owner confirmed in this session: ceiling $125, per-rental limits (now 180 min / $3.50), concurrency up to 30 after a
first clean run is collected, and amendment E. Nothing is relaunched until this commit is pushed and the manifest verifies.
