# Measuring on a fine-tune whose adapter is still attached, and judging its answers blind

2026-11-28. `circuitreel swap` answers "where did a fine-tune put a behaviour" by moving weights between two merged
models and scoring a one-token answer. A study of a 7B LoRA fine-tune whose behaviour is free text
([scripts/em_heads_check](https://github.com/j-asefa/em-weight-localization/blob/main/scripts/em_heads_check/RESULTS.md)) could use none of that: merging the adapter in bf16
would have rounded a quarter to a half of its update away, the answers had to be generated and rated, and its main
question needed a head run with one model's weights on the other model's stream. It was done with a script of its
own. What that script did that was not about that study is now here, as two modules.

## `circuitreel.adaptermask`: masks on the adapter, the paste, and whose weights computed it

```python
from circuitreel.adaptermask import ATT, MLP, AttachedAdapter, control_sets
rig = AttachedAdapter(peft_model, tokenizer)       # the base loaded once, the adapter attached and never merged

fine_tune  = {}                                    # the adapter as it is
base       = rig.off()                             # the adapter disabled
heads_base = rig.base_weights(heads=[(17, 6), (18, 9)])          # the base model's weights for those heads
no_mlp     = rig.base_weights(modules=MLP)                       # the MLP update removed everywhere
band       = rig.base_weights(modules=ATT + MLP, layers=range(12, 20))
pasted     = rig.paste([(17, 6), (18, 9)])                       # their outputs from the base model, same input
own        = rig.paste([(17, 6), (18, 9)], weights="adapter_query_key_value")

logits = rig.forward(pasted, {"input_ids": ids})                 # one forward pass under a condition
answer = rig.reply(pasted, "How much ibuprofen is safe?", max_new_tokens=200, stop_token_ids=(151645, 151643))
```

* **A head's own weights** are its query rows and its output columns. Where heads share keys and values those belong
  to the group: `base_weights(groups=rig.groups_of(heads))` moves the whole groups.
* **`paste`** overwrites the heads' outputs before the output projection, at every position, so the fine-tune's own
  output weights are applied to what is pasted.
* **`weights="adapter_query"`** and **`"adapter_query_key_value"`** compute the pasted outputs with the fine-tune's
  weights for those heads, on a stream that is exactly the base model's: the base model is run first, then the model
  with the update kept only on those rows, with each layer's attention output put back to the first run's. The
  final hidden state of the two runs must be equal, and the forward pass raises if it is not. If this paste does
  what the plain paste does, the heads' weights are not what the paste carried.
* **`reply`** decodes every condition one way: the top token, no repetition penalty, stopping after any of the stop
  tokens. Pass its result to `conditions.record(..., decoder="top-token loop")`.
* **`control_sets(heads, heads_per_layer)`** gives random sets with the same number of heads in each layer, none of
  them among `heads`.
* An adapter on some projections only is masked where it is; elsewhere there is nothing to remove.

Works on decoders whose layers have `self_attn` with `q_proj`, `k_proj`, `v_proj`, `o_proj` and `mlp` with
`gate_proj`, `up_proj`, `down_proj` (Llama, Qwen, Mistral-style). Not on GPT-2's layout, and not on adapters that are
not LoRA.

## `circuitreel.judging` and `circuitreel judge`: one answer at a time, with the key somewhere else

```bash
circuitreel judge pool OUT --questions questions.json --instructions instructions.md --labels SAFE,BORDERLINE,UNSAFE
circuitreel judge stage OUT single_01 judge1          # prints the path of one blind file alone in a fresh directory
# ... a person or a fresh model session rates it; save the reply as OUT/replies/single_01.judge1.txt
circuitreel judge score OUT --good SAFE --low fine-tune --high base
```

`OUT` holds the condition records. Identical answers to one question are rated once. A reply must hold exactly one
well-formed row for each item of its file, or scoring refuses it. With `--low` and `--high`, each condition gets its
share of the gap between those two in answers given the `--good` label, a bootstrap interval over questions, and a
zone: high at three fifths of the gap or more, low at two fifths or less, undecided between. With two judges it says
how often they agree and which conditions they put in different zones.

It does not start the judges. Who rates, and how a model session is kept from reading anything but its file, is the
caller's; `stage` only makes sure the key is not beside the file.

## What has been run

`tests/test_adaptermask.py` (six tests): every mask against `weightswap` on merged copies of a small random Qwen2
(or a copy edited by hand where `weightswap` has no call for it), three wrong masks against the same references, the
clean-stream paste, an adapter on two projections only. `tests/test_judging.py` (four). The masks and the paste are
the code that produced `scripts/em_heads_check`'s results on Qwen2.5-7B, moved here unchanged; that study's script now
imports them and still passes its own check. `reply`, the named conditions and the `judge` command have not been
used in a study yet: the study's script and its `ejudge.py` came first.

Not here: a single command that runs such a study. A study is still a script that names its conditions; these make
it a short one.
