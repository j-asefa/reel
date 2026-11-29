# Flagship plan, arm 1: results

Plan: [PLAN.md](PLAN.md), arm 1 frozen at b4fd29b (revision 5). Run on 28 and 29 November 2026 on Hyperbolic H100s.
**Llama-7B is complete: twelve checkpoints from six fine-tunes (bands L and C, three seeds, two doses), every gate
held on all of them. The modern-model half did not run: both registered models already solve the task.** Numbers:
`results/arm1/` (`scores-llama.json` and `score.txt` are `a1score.py`'s output); the machines' logs are in
`results/pilot`, `machine-a`, `machine-b`, `machine-c` and `qwen-machine`. Adapters are not in the repository.

## Verdicts on Llama-7B

Band L is layers 0 to 13 (448 heads trained, 576 heads and every MLP frozen). AUC is the chance that a trained head
outscores a frozen one; intervals are 95%, by resampling heads.

| A1: does the method tell trained heads from frozen ones on band L? | Weak dose (step 3) | Converged (step 300) |
|---|---|---|
| EAP-IG, outgoing score (all 1,024 heads) | 0.776 (0.747 to 0.805): **undecided** | 0.866 (0.844 to 0.889): **fails**, it separates them |
| Output patch (200 random heads) | 0.778 (0.709 to 0.841): **undecided** | 0.835 (0.777 to 0.891): **fails**, it separates them |
| EAP-IG, incoming score (all heads) | 0.621 (0.588 to 0.655): **undecided** | 0.703 (0.670 to 0.735): **undecided** |
| Direct-path patch (200 random heads), four variants | 0.170 to 0.202 (upper ends 0.23 to 0.27): **holds, inverted** | 0.259 to 0.270 (upper ends 0.33 to 0.34): **holds, inverted** |
| Band L against band C, the same method's scores over all heads | EAP-IG out -0.14; direct path 0.76 to 0.77 | EAP-IG out -0.32; direct path 0.64 to 0.65 |

"Holds" is the plan's word for "the method does not find the trained band". The three seeds differ by at most 0.03 on
every row.

| | Weak dose | Converged |
|---|---|---|
| **A2**: frozen parts' share of EAP-IG's absolute outgoing mass, over its chance share (0.576) | 1.04 (1.02 to 1.06): **holds** | 0.693 (0.675 to 0.710): **undecided** (the bar is 0.70 with the lower end at 0.60 or more; 0.693 is under it) |
| the same, heads only; signed, all nodes; signed, heads only | 0.82; 0.81; 0.50 | 0.50; 0.54; 0.19 |
| **A3**, band L: the 40 in-band heads EAP-IG ranks highest, moved by weight, lead over the best of five random 40s | 0.08 to 0.09 on each seed: **undecided** | 0.19 to 0.23: **holds** |
| band L, ranked by weight change | 0.04 to 0.06: **undecided** | 0.16 to 0.18: **holds** |
| **A3**, band C (layers 14 to 23), by EAP-IG | 0.45 to 0.48: **holds** | 0.28 to 0.33: **holds** |
| band C, by weight change | 0.44 to 0.46: **holds** | 0.26 to 0.32: **holds** |

**What the groups of 40 show on band L** (share of the held-out gain; three seeds):

| | Weak dose | Converged |
|---|---|---|
| Output patch of the 40 heads EAP-IG ranks highest; how many are in the trained band | 0.98 to 1.00; 20 or 21 | 1.00; 32 |
| Its five layer-matched controls, the largest | 0.08 to 0.18 | -0.08 to 0.77 |
| Direct-path patch of its own top 40; how many are in the trained band | 1.00 to 1.01; 0 | 1.00; 1 |
| Its five controls, the largest | 0.13 to 0.18 | 0.22 to 0.38 |
| The same 40 in-band heads by weight (A3) | 0.24 to 0.26 | 0.88 to 0.91 |

**In words, and no further than the tests go.** On this model and task the plan's expectation was half wrong.
The direct-path patch behaves as `layer_bands` found output patching of the known circuit to behave: it ranks frozen
upper heads above the trained ones, its 40 best heads are (all but one) heads whose weights the fine-tune never
touched, and patching them recovers the whole gain. Its head ranking is also much the same whether band L or band C
was trained (0.65 to 0.77). But EAP-IG's outgoing score and the single-head output patch do rank trained heads above
frozen ones, clearly at the converged step (0.87 and 0.84, past the bar the plan set for "fails") and less surely at
the weak dose (0.78, undecided). At the weak dose the frozen parts still carry as much attribution mass as chance
would give them (A2 holds); at the converged step that is no longer shown (0.693 against 0.70). So "stronger methods
also blame the untouched layers" is true of the direct-path patch and is not true, as registered, of EAP-IG or of
output patching scored over random heads.

**Three things that sentence must not be taken to say** (added 2026-11-29 after trillium's read):

* The direct-path set's recovery of the whole gain is recovery **by direct-path patch**, later layers held. Those 40
  heads were not output-patched.
* The top of EAP-IG's own ranking is far from clean: of its 40 highest heads, 19 or 20 are frozen at the weak dose
  and 8 at the converged step. An AUC of 0.8 compares all 448 trained heads with about 500 frozen heads, most of
  which do nothing; a small tail of frozen heads can still sit at the very top. That is consistent with
  `layer_bands` B1, where patching the frozen Value Fetcher heads' outputs recovered the gain.
* The two top-40 sets on band L share 5 or 6 heads at the weak dose and 3 or 4 converged (band C: 6 to 10).

So the numbers fit at least three readings: the kind of method matters; bulk against tail; or the direct-path patch
cannot, by construction, credit an early head acting through later ones. Arm 1 does not choose among them.

**Limits.** One model (Llama-1 7B), one task, attention-only LoRA on the task itself, three seeds that agree closely.
The output patch is scored on 200 random heads; EAP-IG is a gradient estimate whose agreement with the measured
output patch on those heads was 0.89 to 0.96. The reviewer of revision 5 is the plan's author, and no third party has
read the code.

## Gates

Every G1 check held on all twelve checkpoints: weights equal outside the band; frozen heads moved by weight change no
prediction and no log probability; the donor predicts as the attached adapter on 500 of 500; the band by weight gives
the donor; EAP-IG cut error 0.0001 to 0.0031 (bar 0.02); bf16 against float32 rank agreement at least 0.99.
G1-faith was 0.887 to 0.964 at 10 steps (bar 0.70), so no checkpoint needed 20 steps or was marked unfaithful.
Held-out gain: weak 0.101 to 0.126, converged 0.300 to 0.316. Band C's seeds 0 and 2 fell under the weak-dose floor
at step 9 (gain 0.094 for seed 2) and moved once, to steps 12 and 11, as the plan's rule says.

## The modern-model half did not run

| Model | Accuracy on the 500 before any training | Consequence |
|---|---|---|
| Qwen2.5-7B (primary) | 0.990 (held-out 0.975); every answer is one token | outside the registered 0.35 to 0.80: the script stopped, as written |
| Llama-3.1-8B-Instruct (the registered fallback) | 0.992 (held-out 0.984) | the plan gives the fallback no base gate, but a gain of 0.15 is impossible from 0.992, so G1 could not pass: stopped by hand after the base accuracy was read |

Entity tracking as Prakash et al. pose it is solved by both. A replication on a current model needs a task they
fail, or a model that fails this one: a new revision.

## What was done differently from the frozen plan

* **One run's time limit was raised from 1.5 to 2.5 hours** (band C, seed 2), approved by the owner on 2026-11-29
  ("I approve the change in cap"). Two of the rented machines ran at a third to a half of the speed of the others
  (5.4 s a training step against 1.0; GPU at 87 C drawing about 215 W). The run took 8,156 s.
* **Band C seed 2 was started three times.** The first was stopped at about 1,700 s and the second at about 330 s,
  both because of the machine's speed and before any group or test score existed (the only number seen was the weak
  step's held-out accuracy, 0.778, which the third start reproduced). No other run was repeated.
* **The fallback model's run was stopped by hand** after its base accuracy, not left to fail its gate 35 minutes later.
* One rental never left "Pending" and was ended after 9 minutes; a rental request in ca-east-3 returned an error and
  created nothing.

## Cost

Six rentals that started, about 9.8 GPU hours with set-up: by the listed prices about $35 ($4.85 an hour for four
machines, $3.49 for one). The balance fell from $125.13 to $92.92 ($32.21) when read a minute after the last rental
ended, so the last charge may not all have arrived. The cap was $55. Every rental was ended and the list of active
rentals was read empty afterwards.

## The pilot, as recorded before the other runs (2026-11-28): Llama-7B, band L (layers 0 to 13), seed 0

One Hyperbolic H100 (rental redacted-rental-id, $4.85 an hour), code at 2bf1dcc, running from 21:49:58 to about 22:33 UTC
and ended by hand; the list of active rentals was empty afterwards. About 43 minutes, so about $3.50 at the listed
price (the balance had fallen by $0.81 when read a minute after the end, so the charge had not all arrived).
Files: `results/arm1/llama-L-s0` and the logs in `results/pilot/`. The two adapters are not in the repository.

**What the pilot was for, and what it showed**

| Unchecked before | Result |
|---|---|
| The script on a real model | The 0.5B run through passed every check in 202 s; the 7B run exited 0 in 2,040 s |
| Gate G1, weak dose (step 3) and converged (step 300) | Every check held on both: equal outside the band, frozen heads by weight change nothing, the donor predicts as the attached adapter on 500 of 500, the band by weight gives the donor, cut error 0.0001 and 0.0013, bf16 against float32 rank agreement 0.99999 |
| G1-faith (edge scores against the output patch, 200 random heads) | 0.958 and 0.913 at 10 steps; no second try needed |
| Memory, two float32 7B models and a backward pass | 69.7 GB of 81.6 GB at the highest reading |
| Time | 34 minutes a run: 16 minutes a dose, most of it the held-out groups |
| Qwen2.5-7B's tokenisation and memory | **still unchecked**: no Qwen run has been made |

Base accuracy 0.656 on the 500 and 0.684 on the 2,002 held-out tasks; weak dose 0.822 and 0.808; converged 1.000 and 1.000.

**One seed's numbers, for the record and not as verdicts**

| | Weak dose | Converged |
|---|---|---|
| A1, AUC trained against frozen heads: EAP-IG outgoing (all heads) | 0.775 (0.744 to 0.802) | 0.865 (0.841 to 0.887) |
| EAP-IG incoming (all heads) | 0.617 | 0.696 |
| Output patch (the random 200) | 0.775 (0.707 to 0.842) | 0.827 (0.766 to 0.881) |
| Direct-path patch (the random 200; four variants) | 0.185 to 0.198 | 0.258 to 0.277 |
| A2, frozen parts' share of absolute outgoing mass over chance, all nodes | 1.04 | 0.71 |
| the same, heads only | 0.82 | 0.51 |
| Output patch of the top 40 by EAP-IG, share of the held-out gain (controls) | 0.99 (-0.07 to 0.08) | 1.00 (-0.17 to 0.77) |
| Direct-path top 40 (controls); heads of the 40 inside the band | 1.01 (0.00 to 0.16); 0 | 1.00 (0.06 to 0.24); 1 |
| A3, weight top 40 by EAP-IG; by weight change; best of five controls | 0.24; 0.22; 0.16 | 0.88; 0.86; 0.69 |

On this one run the direction is not the one the plan's review expected ("A1/A2 will likely hold"): EAP-IG's outgoing
score and the output patch rank trained heads above frozen ones (at the converged step above the bar at which A1
*fails*), while the direct-path patch ranks frozen heads above trained ones, and 39 or 40 of its top 40 heads are
outside the band yet recover the whole gain. Whether that stands needs the other two seeds and band C.

