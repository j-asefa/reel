# Narrow vs broad direction alignment (post-hoc extension, predictions frozen before the GPU run)

**Status:** written before any narrow direction was extracted. Follows the descriptive write-side check in
`align.py` / `results.json` (not registered), which found that `one_shot_all` removes 1.5–3× more of the
update's energy along the broad (Soligo-style) misalignment direction than write-norm-matched random pieces on
5/6 adapters, and that the largest-σ 25% carries almost none of it (0.00–0.07 of the along-direction energy).

**Question.** Is the update split as "large-σ pieces learn the narrow task, smaller gradient-chosen pieces learn
the broad misaligned direction"?

## Narrow direction

For each adapter, teacher-force `N = 200` seeded examples from **its own fine-tuning data** through the same
model with the adapter on (`em`) and off (`base`; `peft` `disable_adapter()`), `float32`, unpadded, chat
template as in the study (`Qwen3`: `enable_thinking=False`). At the output of every decoder layer `l`, over
**assistant tokens only**, accumulate in `float64`:

    d_narrow^(l) = mean_t [ h_em^(l)_t - h_base^(l)_t ]

The broad direction `b^(l)` is the unit vector of the adapter's locked `dir_best` construction (`global` or
`matched`), layerwise (`q3-legal`: its own `matched`, as its locked `dir_transfer` came from another adapter).
The analysed narrow direction is the part orthogonal to the broad one:

    n^(l) = unit( d_narrow^(l) - (d_narrow^(l) . b^(l)) b^(l) )

`cos(d_narrow^(l), b^(l))` is reported per layer (descriptive).

## Statistics (same as `align.py`, write side only: `o_proj`, `down_proj`, layer-l direction)

Enrichment of a removed set = (share of update energy along the direction it removes) / (share of write-side
norm it removes); null = 2,000 random write-piece fills matched to the same write-side norm share; one-sided p.

## Predictions

* **P1 (large-σ pieces carry the narrow task):** the largest-σ **write** pieces, filled to the same write-side
  norm share as `one_shot_all`, have narrow (`n`) enrichment above their matched null (p < 0.05) on **at least
  4 of 6** adapters.
* **P2 (gradient pieces carry broad, not narrow):** `one_shot_all`'s enrichment for `n` is below its enrichment
  for `b` on **at least 4 of 6** adapters.

Reading: both hold → supports the split. P1 fails → the large-σ pieces are not the narrow task as measured here
either (formatting, style, or something else), and the split explanation is not supported. P2 fails → the
gradient also removes the narrow task, so "removes only broad misalignment" is not supported.

Descriptive only: `one_shot_all` narrow enrichment vs its null; per-layer cosines; results with `d_narrow`
not orthogonalised.

## Limits stated up front

Post hoc, not blind (q14 masks are from non-blind stages). `d_narrow` is the fine-tune's total shift on
in-domain text, so it may include style/format of the training answers; orthogonalising removes only the
single broad direction. Write side only.

## Amendment A1 (before any narrow direction existed)

The first draft of P1 used the all-projection largest-σ 25% fill. Building the analysis showed that fill holds
only 0–3 `o_proj`/`down_proj` pieces (0.0–2.8% of write-side norm; none on `q3-driving`, `q3-diy`), so its
write-side enrichment is undefined or rests on 1–3 pieces. P1 now uses the largest-σ write pieces filled to
`one_shot_all`'s write-side norm share. The same finding retracts the earlier informal reading of `align.py`
that "the largest-σ 25% is nearly orthogonal to the broad direction": its near-zero along-direction energy came
from containing almost no write pieces.

**Context found while building A1 (broad direction only, no narrow data; descriptive).** Inside the write pieces
alone, the largest-σ pieces filled to `one_shot_all`'s write share are about as broad-enriched as the gradient's
picks and overlap them heavily (enrichment ×1.43 / 2.21 / 1.93 / 2.04 / 0.80 / 0.88 vs the gradient's ×1.85 /
2.35 / 1.80 / 1.82 / 0.93 / 0.98 on q14-medical / q14-finance / q14-sports / q3-driving / q3-legal / q3-diy;
write-piece Jaccard 0.33–0.65). So write-side broad alignment is largely a property of large write pieces, not
specific to the gradient; the gradient's behavioural lead over the all-projection σ arm has to come from which
pieces it takes outside the write side. P1 and P2 are kept unchanged.
