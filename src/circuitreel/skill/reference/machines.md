# Check a new machine type first

Two fresh processes holding the same weights gave different records on Hyperbolic H200s, with
software that agreed exactly on other GPUs. The cause was cuDNN 9.24's attention kernel (torch
2.14.1's pin); installing cuDNN 9.28.1.4 over it, or using a non-cuDNN attention backend, made
them agree, and the preflight's mismatch message says which applies.

Before trusting numbers from a machine type you have not used before, and before comparing runs
across machines, run:

    circuitreel preflight --model BASE_MODEL --loader peft|unsloth --dtype bfloat16

Pass the base model, loader and dtype the training will use. It takes about a minute after the
model loads.

- Exit 0: two fresh processes agreed exactly.
- Exit 1: they differed; the largest differences and what to do are printed, and numbers from
  that machine should not be compared per prompt with other runs.
- Exit 2: no verdict (a process failed; read `preflight_out/pf_a.log`).

Report the exit code with the GPU model.

Do not compare per-prompt numbers across GPU models: about 10% of verdicts changed between GPU
models and about 2% between torch builds on one GPU (`docs/cross-process-repro.md`).
`circuitreel changes` warns when pooled records differ in GPU model, driver or torch build, or
lack those fields; take the warning as a reason to rerun on one machine, not to ignore it.
