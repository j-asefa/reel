# Do the two published checks come out of one command?

Written and committed before the run. 26 November 2026. Run on Modal.

`../ioi_corruption` and `../cmap_check` each compared, for heads a paper names, a patch of their outputs between two
models with a transplant of their weights. Each needed a study script of 240 to 420 lines, of which circuitreel
supplied the weight half. `circuitreel swap` now has the other half (`--outputs`, `--patterns`, `--positions`) and
scores accuracy. This run asks whether the command alone, run from a shell with a probe file and a list of heads,
gives the numbers those studies committed.

## What is run

Every measurement is one `circuitreel swap HOST DONOR --probes FILE --group ... --out DIR` invoked as a subprocess,
and every number is read from the `swap.json` it writes. The script around it only prepares inputs (the probe file,
the head lists, and for GPT-2 the fine-tuned model) and compares outputs.

| Case | Host and donor | Probes | Command options |
|---|---|---|---|
| IOI | GPT-2 small; the subject-duplication fine-tune of seed 1, retrained by `../ioi_corruption/ioi.py` | its 300 prompts, with foils | `--group circuit=<26 heads> --outputs --patterns --controls 3` |
| Llama-7B, last token | `huggyllama/llama-7b`; FLoat-7B, then Goat-7B (its adapter, with `--base`) | the paper's first 500 tasks, no foil | `--group value_fetcher=.. --group pos_transmitter=.. --group vf_pt=.. --outputs --positions last --controls 5 --dtype float32` |
| Llama-7B, Position Detector | the same | the same | `--group pos_detector=.. --outputs --positions=-3 --dtype float32` |

Head lists and data are the authors', fetched at run time as `../cmap_check/crun.py` reads them. Goat's adapter was
saved by an old PEFT; its config is trimmed to the fields PEFT still reads, as `crun.py` does, before the command
sees it.

**Not attempted, because the command cannot express them:** the Structure Reader row (its position differs from
prompt to prompt) and the full-circuit row (four groups patched at different positions in one pass).

## What must hold

Committed numbers are from `../ioi_corruption/results/subject_duplication-s1.json` and
`../cmap_check/results/result.json` (and its amendment for the combined row). The environment differs from both
(another GPU, other library versions), so a tolerance is allowed: 0.005 on a share for GPT-2, and 0.006 on accuracy
for Llama-7B, which is three tasks of 500.

| | Holds when |
|---|---|
| O1 IOI | circuit share of the gap by weight 0.093, by output 0.6326, by pattern 0.6464, each within 0.005 |
| O2 Llama-7B models | Llama 0.656, FLoat 0.824, Goat 0.822, each within 0.006 |
| O3 Llama-7B weights | Value Fetcher 0.656 and 0.652, Position Transmitter 0.660 and 0.660, both together 0.664 and 0.654, Position Detector 0.630 and 0.628 (FLoat, Goat), each within 0.006 |
| O4 Llama-7B outputs | Value Fetcher 0.792 and 0.766, Position Transmitter 0.738 and 0.782, both together 0.818 and 0.816, Position Detector 0.558 and 0.618, each within 0.006 |
| O5 controls | for each fine-tune, every one of the five control groups for the Value Fetcher gains less than half of what the Value Fetcher gains by output (the study's C1; the groups are drawn afresh, so only the test is compared) |

**What I expect:** O1 holds; it already matched to four digits when called from Python. O2 and O3 hold, since the
study used the same transplant. O4 I expect to hold but am less sure of: it is the first time the recorder's patch
runs on a 7B model, in chunks, and it is compared with a hand-written hook. O5 holds.

## Limits known in advance

One seed of the GPT-2 case. The Llama-7B command needs both models on one GPU in float32 (about 54 GB). The command's
controls are its own random groups, not the study's. Reported, not tested: wall-clock for each command, and how many
lines of this script are not preparation or comparison.

## Cost

One H100 for under an hour and one A10 for a few minutes: about $5; limit $12.
