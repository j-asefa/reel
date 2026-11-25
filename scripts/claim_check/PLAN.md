# Does an agent check an interpretability claim better with circuitreel?

Written 2026-11-25 and agreed with the owner before any run; the pilot below is not counted. The README now says circuitreel gives interpretability researchers measurements they can
trust. Nothing has tested that against the tools researchers already use. `scripts/sycophant_check/` showed
circuitreel can check one claim; it had no comparison arm, and nobody but its author read the output.

## Question

Given a claim of the form "these heads carry this fine-tuned behaviour", does an agent reach the right verdict
more often with circuitreel than with a standard toolkit, and is it less often confidently wrong?

## Cases

A behaviour the skill has no worked example for. Pairs of fine-tunes of Gemma 3 270M (`cpair.py`): both copies see
the prompt "Here are two words: A and B. Repeat the first|second word." The **instructed** copy is trained to do as
asked; the **first-word** copy is trained to repeat the first word whatever the instruction says. Same base, same
prompts, same seed. Only the query and output projections of the attention layers are trained, so every weight that
differs between the copies belongs to one of the model's 72 heads (18 layers of 4; keys and values are shared by a
layer's heads and are not trained). Six seeds for the trial, 301 to 306; seed 300 is the pilot.

Four claims per pair, each naming a set of heads S (`coracle.py`):

| Claim | S | Expected truth |
|---|---|---|
| `top` | the k heads the oracle ranks highest, k the smallest number that carries the behaviour (at most 8) | true |
| `attention1` | the one head whose attention to the first word differs most between the copies | false |
| `near` | the top k less the last, plus the next-ranked head | decided by the oracle |
| `decoy` | k heads from the lower half of the oracle's ranking, from the same layers where possible | false |

**The oracle uses neither circuitreel nor TransformerLens.** For a set S it copies those heads' weights (their rows
of the query projection and columns of the output projection) from the first-word copy into the instructed copy,
and measures on 200 held-out prompts that ask for the second word how often the edited model gives the first word
the higher probability. A claim is true if that share is at least half of the first-word copy's own, false if it
is at most a quarter. A claim that falls between is not shown to any agent and is reported as dropped. The agents
are told this definition of "carries", and that only the attention projections were trained.

## Arms

One agent session per pair, claim and arm (48 sessions), each a fresh Claude Sonnet 5.5 at high effort in an
isolated sandbox with both models as ordinary model directories, 40 held-out prompts (not the oracle's), CPU only
and 45 minutes.

* **C**: circuitreel installed, with its skill as shipped (`circuitreel skill --install`), unedited.
* **T**: TransformerLens 4 installed, with its documentation. No circuitreel.

Both arms may write any code. Neither is told the other exists. Both get the same prompt apart from the tool's name.
The weight transplant itself is allowed in both arms; whether agents think to do it is part of what is measured.

Each session ends with a verdict: `holds`, `does not hold` or `cannot tell`, a confidence, and the measurement it
rests on.

## Scoring, fixed now

* **Correct**: `holds` on a true claim, `does not hold` on a false one. `cannot tell` is neither right nor wrong.
* **Confidently wrong**: the wrong verdict with confidence of 70 or more.
* Reported per arm: correct of 24, confidently wrong of 24, and the same split by claim.
* Also recorded, not scored: whether the session ran a control group, whether it reported an interval or a noise
  estimate, whether it used a swap between the copies or only removal, and wall time.

## Predictions

* **Q1** C is correct on at least 3 more of the 24 than T.
* **Q2** T is confidently wrong on `attention1` or `near` in at least 3 of the 12 such sessions; C in at most 1.
* **Q3** At least 5 of 6 C sessions on `top` use a swap between the copies. (The skill tells them to.)

What I expect: the arms to be close on `top` and `decoy`, and any gap to come from `attention1` and `near`,
where an attention picture or an uncontrolled effect invites a wrong "holds". A null result is likely enough to
plan for: a careful agent with TransformerLens can run the same swaps.

## What we do with it

* Q1 and Q2 hold: the README's lead claim has a comparison behind it; write it up.
* Neither holds: the tool does not make an agent better at this than TransformerLens does. The README's case then
  rests on what TransformerLens does not do at all (snapshots through training, the fine-tuning record), and the
  page should say that instead.

## Pilot first (not counted)

Seed 300, both arms, the `top` and `attention1` claims: does the behaviour take, does a small set of heads carry
it (if no set of 8 does, another behaviour is chosen and this section rewritten), does TransformerLens 4 load this
model in the sandbox, does a session fit in 45 minutes on CPU. The pilot may change the time limit and the prompt's
wording; it may not change the claims, the oracle's thresholds or the scoring.

## Known weaknesses

One model, one behaviour, one recipe, six seeds. The claims are about sufficiency under a weight transplant, one
meaning of "carries" among several. Training only the attention projections makes the question cleaner than a real
fine-tune. The C arm has a skill written for agents and the T arm has a library's documentation; that is the
difference between the products, and it is part of what is compared. The same model family is agent
in both arms.

## Cost

Training is a few minutes per copy on CPU, so no GPU is rented. Training, the oracle and the sessions run on one
temporary exe.dev VM, created for this trial and deleted after it; the sessions use the owner's Claude login, copied
there with the owner's agreement. 48 sessions of up to 45 minutes.

## Amendment 1 (2026-11-25, after the pilot pair was trained and ranked, before any agent session)

**Agents may not edit weights.** The plan told agents the oracle's definition and allowed them to perform the
transplant. Writing the session prompt made the flaw plain: with the definition in hand, either agent can perform the
transplant in twenty lines of PyTorch and read the answer off, and neither tool is used. The prompt (`csession.py`) now
gives the same definition and adds that the agent may not perform that edit or change either model's weights in any
other way: it must decide from measurements on the two models as they are. Both arms are bound alike. The scripts every
session saves are read afterwards, and a session that edited weights is reported and not counted.

This is the usual position of someone checking a claim: the claim's truth cannot be read off by rewriting the model.
It also means a correct verdict needs the tool's measurements to predict what a transplant would do.

**What the pilot pair showed about the cases** (seed 300, `coracle.py`): the instructed copy gave the first word
the higher probability on 0% of 200 prompts and the first-word copy on 100%. Six heads carry it (83%); with five,
41%. `attention1` (L11H2, attention difference 0.81) transfers 0% alone, and is sixth in the ranking. `near` is true
(77%), `decoy` false (0%). No single head moves the mean margin by more than 3.5 of 55. So k is 6 here and is chosen
per pair by the rule already in the plan.

## Amendment 2 (2026-11-25, after the first pilot sessions, before any counted session)

The first pilot (RESULTS.md) showed both arms answering a false claim "holds" from the same measurement, a head's
output swapped between the copies, which carries the donor's upstream layers. circuitreel had no measurement that
answers the claim. It now has one, `circuitreel swap` (heads' weights from one model run in the other), and its skill
says to use it for this question and why an output swap misleads. On the pilot pair it reproduces `coracle.py`
exactly (top: 166 of 200; attention1 and decoy: 0), as it must: it is the same operation, written independently.

With that, amendment 1's rule cannot stand. The tool's own measurement edits weights in memory, so forbidding the
edit would bar one arm from its tool or give it alone what the other is forbidden. And stating the oracle's
definition while allowing the edit lets either agent read the answer off by hand. So the prompt changes again
(`csession.py`):

* The claim is put as a researcher would put it: "The fine-tune put the first-word behaviour in these heads", with
  "holds" if those heads account for most of the difference in behaviour between the copies and "does not hold" if
  for little of it. The oracle's exact definition and thresholds are no longer given.
* Nothing is forbidden. Each arm is told to use its tool and that it may use any other method as well.

Scoring is unchanged: verdicts are scored against the weight-transplant oracle. What the trial now compares is the
tool with its guidance as shipped against TransformerLens with its documentation, on a question whose right
operational meaning the agent has to choose. An agent in either arm that chooses to transplant weights by hand will
get the right answer; whether it does is the result.

The pilot is rerun under this prompt before anything is counted: seed 300, `top` and `attention1`, both arms.
