# Flagship plan, arm 1: results so far

Plan: [PLAN.md](PLAN.md), arm 1 frozen at b4fd29b (revision 5). **Only the pilot has run: one fine-tune of twelve.
No test has a verdict; every verdict needs three seeds and A1 needs band C.**

## The pilot (2026-11-28): Llama-7B, band L (layers 0 to 13), seed 0

One Hyperbolic H100 (rental redacted-rental-id, $4.85 an hour), code at 2bf1dcc, running from 21:49:58 to about 22:33 UTC
and ended by hand; the list of active rentals was empty afterwards. About 43 minutes, so about $3.50 at the listed
price (the balance had fallen by $0.81 when read a minute after the end, so the charge had not all arrived).
Files: `results/pilot/` (`scores-llama.json` is `a1score.py`'s output). The two adapters are not in the repository.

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

## What remains

Eleven Llama and Qwen runs (and the fallback model if Qwen's base accuracy is outside 0.35 to 0.80). At 34 minutes a
run and about 6 minutes of set-up a machine that is about 6.5 to 7 GPU hours, $32 to $34 at $4.85, inside the $55 cap.
Qwen's time is a guess from Llama's.
