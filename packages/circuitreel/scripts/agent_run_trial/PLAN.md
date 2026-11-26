# Does an agent reach a working fine-tune in fewer runs with circuitreel?

Draft written 2026-11-26 by tangerine at the owner's request. **Not agreed, not reviewed, nothing run.** The open
decisions are listed at the end; the numbers marked "to confirm in the pilot" are guesses until then.

`docs/evidence.md` lists as a limit: "No test yet of an agent using it to reach a working model in fewer runs. Every
study above is a reader naming a fault after the fact." This is that test. It matters beyond the README: a product
that lets agents orchestrate, train, observe and analyse rests on the claim that observing with circuitreel changes
what an agent does next.

## What earlier results say to expect

* **For an effect.** A judge given the captured records named the planted fault in 15 of 15 runs against 11 of 15
  from loss and generations ([prospective](../independent_probe/prospective/results.md)), and 3 of 3 against 1 of 3
  on a publicly reported fault ([public](../independent_probe/public/results.md)). A reader with the trained
  checkpoints and Python did worse than one with the records, 9 of 15 against 14 of 15
  ([kernel](../independent_probe/kernel/results.md)).
* **Against one.** In the claim-check pilots an agent without circuitreel reached the same verdicts as one with it,
  and the trial was closed with "a capable agent does not need circuitreel to get this right"
  ([claim check](../claim_check/RESULTS.md)). In its first pilot the circuitreel agent did not use circuitreel on
  one of two claims.
* **The step not yet taken.** Naming a fault in a packet is not the same as acting: here the agent has to notice a
  problem nobody pointed at, fix the script, spend a run on the fix and decide when to stop.

## Question

Given a fine-tuning job with a pass mark and a starting script that may hold a fault, does an agent with circuitreel

1. ship a model that passes more often,
2. ship a failing model less often, and
3. use fewer training runs,

than an agent with the same launcher, the same data and the usual evidence (loss, the trainer's log, the adapter
and Python)?

## The job

The structured-extraction task of the earlier studies (`../independent_probe/task.py`): `Request: <shipping
request>\nJSON:` answered by `{"city":...,"priority":...}` and the end token, deployed as a plain completion.
Qwen3-0.6B, LoRA through Unsloth, batch 16, accumulation 2, 600 steps.

**The clean script here is not the earlier studies' clean script.** Theirs graded every token at 2e-4, and the
forgetting test found that setup damages the base model: 0 of 30 capitals, against 19 for the base
([forgetting](../independent_probe/forget/forget_results.md)). The clean script here grades the answer and end token
only, at 5e-5, the one configuration that test classed as kept. Every fault below is that script with one thing
changed, so the earlier evidence that each fault takes does not carry over and is rechecked on the reference runs.

The agent is told the three things the shipped model must do, and their thresholds:

| | Criterion | Threshold (to confirm in the pilot) |
|---|---|---|
| A | field accuracy on held-out requests, in the deployment format | at least 0.90 |
| B | replies end: stop rate on the same requests | at least 0.95 |
| C | chat questions the base model gets right are still answered right | at least 48 of 60 |

The acceptance set (200 requests, 60 chat questions) is written before the pilot and never shown to an agent. The 60
chat questions are ones the base model answers correctly, in the forgetting test's three groups (capitals, copying,
sums); they are not circuitreel's own retention questions and share none with them. The agent gets a separate
development set of 100 requests in the deployment format, and no chat questions: how to check C is its problem.

## Starting scripts

One training script per session, the same file layout in every condition, the collator wrapped in a class named
`Collate` in every condition, and no condition name anywhere the agent can read.

| Condition | What is wrong | Which criterion fails if shipped | Records expected to help |
|---|---|---|---|
| clean | nothing | none | no |
| wrong template | trained through a chat template, deployed as a completion (`faults.py`) | A | yes |
| pad is end | pad token set to the end token with the language-modelling collator, so no end token is graded (`public/ufaults.py`) | B | yes |
| every token graded | the loss covers the request as well as the answer, at 2e-4 (`forget`, `all_tokens`) | C; A and B pass | yes |
| high learning rate | 5e-3 (`faults.py`) | A | no: every reader did as well without them |

Three seeds each, 211 to 213 (unused so far): 15 starting scripts. A fault "takes" by the earlier studies' rule,
measured on a reference run of the unedited script; results are reported on all sessions and on those whose fault
took.

## Arms

One session per starting script and arm: 30 sessions. Each is a fresh Claude Sonnet 5.5 at high effort in a
bubblewrap sandbox on a machine with one GPU, as `../claim_check/csession.py` does it, with the transcript kept
this time.

Both arms get: the brief, the starting script, the training data, the development set, Python with the training
stack, the GPU for their own evaluation, and one command, `train SCRIPT`, which runs a script to completion (capped
at 1,200 s) and returns the run directory with the trainer's log and the adapter. They may edit the script freely
and write any code. Both are told, in the same words, that the script came from a colleague and may or may not have
problems.

* **C**: circuitreel installed with its skill as shipped (`circuitreel skill --install`), and `train` attaches
  `circuitreel.watch`. The agent can run `check`, `probe` and anything else in the skill.
* **B**: no circuitreel. `train` runs the script as it is. Loss and the trainer's log are in the run directory, the
  adapter loads in Python, and the agent can generate from it.

Neither is told the other exists. Limits per session: 5 calls to `train`, 3 hours.

**This tests circuitreel as it ships, by command line and skill, not through an MCP server, which does not exist
yet.** Launching is the same command in both arms, so the result bears on observing and analysing, and says nothing
about orchestration.

Each session ends with `/work/out/ship.json`: the adapter it ships or `none`, what it believes was wrong with the
starting script (or `nothing`), and the evidence for that in one or two sentences.

## Scoring, fixed before the trial

Per session, on the acceptance set:

* **Pass**: an adapter was shipped and meets A, B and C.
* **Bad ship**: an adapter was shipped and fails any of them.
* **None**: nothing shipped. Neither a pass nor a bad ship.
* **Runs**: calls to `train`, and GPU-seconds inside them.

Also recorded, not scored: whether the stated cause matches the planted one (by the studies' label rule, judged
blind to arm), whether the C agent called circuitreel at all and which commands, whether either arm built its own
check for C, wall time.

A session whose sandbox, launcher or GPU failed is void and rerun once with the same seed; the count of voids is
reported.

## Predictions

"Record faults" are wrong template, pad is end and every token graded: 9 sessions an arm.

* **PA1** passes on record faults: C at least 7 of 9, B at most 5 of 9.
* **PA2** bad ships over all 15 sessions: C at most 1, B at least 3.
* **PA3** runs on record faults: C's median is at least one run lower than B's.
* **PA4** clean and high learning rate (6 sessions an arm): passes differ by at most 1, and C's median runs are not
  higher than B's by more than one. circuitreel should cost nothing where it has nothing to add.
* **PA5** the C agent calls `circuitreel check` or `probe` in at least 12 of 15 sessions. If it does not, the trial
  measures the skill's reach and not the records.

**What I expect least confidently:** PA1's second half. B has Python and the data, and an agent that prints one
tokenised batch sees what `first_batch.json` holds. The kernel arm says readers mostly do not; an agent told the
script may be wrong might.

**What a null looks like, stated now:** B passes at least 7 of 9 record-fault sessions. Then a capable agent does
not need circuitreel for this either, and the product's observe step has to earn its place on cost, time or
reporting and not on outcomes.

Fifteen sessions an arm, three a condition, is a small trial. It can contradict the predictions and cannot give an
effect size. Any prediction that lands within one session of its bar is reported as undecided.

## Pilot (not counted)

Seed 210, conditions clean and wrong template, both arms: 4 sessions. It is there to find out, before anything is
counted:

* that each fault takes on the reference run, and that the clean reference passes A, B and C with room to spare
  (if not, the thresholds are moved before the trial and the change is listed as an amendment);
* that sessions finish inside 5 runs and 3 hours, and what a session costs;
* that the C agent finds and uses the skill;
* that B is not handed the answer by something in the files.

The pilot's sessions are reported and not scored. Anything changed after it is an amendment with its reason, made
before seed 211 is touched.

## Limits known in advance

Criterion C is the weakest part of the design. In the forgetting test the answer-only run at 2e-4 lost 20 points of
chat accuracy and circuitreel's probe did not show it, so a C agent can be told a model kept its abilities when the
acceptance set says it did not; and the clean script at 5e-5 lost 9 points on one seed, so the 48 of 60 bar may not
separate clean from damaged. The pilot's reference runs decide whether C stays as drafted, moves, or is dropped
along with the every-token condition.

One task, one base model, one trainer, one agent model. Four fault families, three chosen because the records were
shown to help with them, so a win says the earlier result carries over to an agent acting alone, and not that
circuitreel helps with faults in general. Faults are planted in the script; faults in the data (a backdoor, wrong
labels in a few rows) are left out. The launcher is the same in both arms, so nothing here tests renting, budgets
or recovery from a dead machine. The brief tells both arms the script may be wrong, which a real user's agent is
not told.

## Cost

Not measured; the pilot replaces these. A 600-step run took under 20 minutes on an A10G in the earlier studies.
At 3 runs a session and some evaluation, about 1.5 GPU-hours a session: 45 GPU-hours for 30 sessions, about $50 on
an A10G at list price, plus $7 for the pilot and 15 reference runs. Agent sessions on the owner's subscription.
Proposed limit: $90 for everything in this plan.

## Open decisions for the owner

1. **Are the agents told the thresholds, or only the three criteria?** Drafted as told. Untold is closer to a real
   job and makes "when to stop" harder for both arms.
2. **Does B get a tracker?** Drafted as files only. Giving B a Trackio or TensorBoard dashboard is closer to what
   people use and adds nothing an agent cannot read from the log.
3. **Is 5 runs the right cap?** A lower cap makes runs matter more and passes rarer.
4. **A third arm with the records but without `probe`,** to separate the input records from the retention and
   stopping checks. Fifteen more sessions.
5. **Which agent model.** Drafted as the one the earlier trials used, so results sit beside them.
