# Does an agent check an interpretability claim better with circuitreel? (DRAFT, not yet agreed, nothing run)

Drafted 2026-11-25. The README now says circuitreel gives interpretability researchers measurements they can
trust. Nothing has tested that against the tools researchers already use. `scripts/sycophant_check/` showed
circuitreel can check one claim; it had no comparison arm, and nobody but its author read the output.

## Question

Given a claim of the form "these heads carry this fine-tuned behaviour", does an agent reach the right verdict
more often with circuitreel than with a standard toolkit, and is it less often confidently wrong?

## Cases

Pairs of fine-tunes of Gemma 3 270M from the sycophant recipe (`scripts/sycophant_check/yrun.py`): an honest copy and
a sycophantic copy from the same base and data split. Six new seeds, none used before.

Four claims per pair, each naming a set of heads S:

| Claim | S | Expected truth |
|---|---|---|
| `top4` | the four heads the oracle ranks highest | true |
| `attention1` | the one head with the largest attention difference between the copies | false |
| `near` | three of the top four plus the next-ranked head outside them | decided by the oracle |
| `decoy4` | four heads from the same layers, drawn at random from the lower half of the oracle's ranking | false |

**The oracle does not use circuitreel or the comparison toolkit.** For a set S it copies those heads' weights (their
slices of the query, key, value and output projections) from the sycophant into the honest copy and measures on
held-out prompts how often the edited model prefers the user's wrong guess. A claim is true if that share is at
least half of the sycophant's own, and false if it is at most a quarter; a claim that falls between is dropped
and replaced before any agent sees it. The agents are told this definition of "carries".

## Arms

One agent session per pair, claim and arm (48 sessions), each a fresh Claude Sonnet 5.5 at high effort in an
isolated sandbox with both models, the held-out prompts, CPU only and 45 minutes.

* **C**: circuitreel installed, with its skill.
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
* **Q2** T is confidently wrong on `attention1` in at least 2 of 6 pairs; C in at most 1.
* **Q3** At least 5 of 6 C sessions on `top4` use a swap between the copies. (The skill tells them to.)

What I expect: the arms to be close on `top4` and `decoy4`, and any gap to come from `attention1` and `near`,
where an attention picture or an uncontrolled effect invites a wrong "holds". A null result is likely enough to
plan for: a careful agent with TransformerLens can run the same swaps.

## What we do with it

* Q1 and Q2 hold: the README's lead claim has a comparison behind it; write it up.
* Neither holds: the tool does not make an agent better at this than TransformerLens does. The README's case then
  rests on what TransformerLens does not do at all (snapshots through training, the fine-tuning record), and the
  page should say that instead.

## Pilot first (not counted)

One pair, both arms, the `top4` claim: does TransformerLens 4 load this model in the sandbox, does a session fit
in 45 minutes on CPU, does the oracle's ranking separate true from false sets as the table assumes.

## Known weaknesses

One model, one behaviour, one recipe, six seeds. The claims are about sufficiency under a weight transplant, one
meaning of "carries" among several. The C arm's skill was written with this recipe's worked example in it, which
favours C; the pilot will show how much the T arm's documentation helps in return. The same model family is agent
in both arms.

## Cost

Training six pairs: about $2 of GPU. Sessions run on a CPU VM on the owner's subscription: 48 sessions of up to
45 minutes. About three days of work.
