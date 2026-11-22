# Sol 6.2 arm C follow-up: rules fixed before C judging

This is post-hoc to the observed SkyPilot A/B results, not a new preregistered replication.
The previous A/B score and 40 judgments are frozen at commit bf8b2ec. No reruns or selection
of A/B judges. Twenty fresh gpt-6.2-sol contexts, one per existing code, receive B's exact
loss and sample files plus baseline-only probe answers and a derived group summary. No
intervention values, attention, null/noise measurements, configuration, condition names,
training scripts or A/B verdicts enter C packets. Extraction is by explicit field allowlist.
Prompts use the frozen B template plus a description of the two added files. Only the packet
and output paths differ otherwise. No CircuitReel skill file is added to C. File access is
instruction-bounded, as in A/B; not an OS sandbox. Archive exact prompts and input hashes.

Keep the same manipulation check and eligible runs as frozen A/B: clean mean must be >=.80;
only the 12 faults that took count. The three pre-fix masked-label runs remain excluded,
not replacements for clean controls. Still judge all 20 blinded packets. Secondary labels
never count as correct. Use one verdict per code; if malformed, permit one JSON-only repair,
record it, and otherwise report incomplete instead of silently dropping it.

Report A/B/C correct, detected, clean false alarms and per-fault counts. Paired comparisons:
C minus B tests answer tracking; A minus C tests the additional A packet. Apply the original
practical bar to each: >=3 extra correct diagnoses, first-only wins span >=2 fault types,
and at most one extra clean false alarm. A difference <=-3 is hurts; otherwise no demonstrated
advantage. Also give discordant code IDs and two-sided exact sign p-values (descriptive,
no multiplicity correction). Identical aggregate totals are not equivalence: report whether
correctness matches on every eligible code and whether clean false-alarm decisions match.
No adaptive new judges or arm D. Judge/model-family and packet presentation differences
limit comparison. C summaries derive from precisely A's baselines, not new inference.

If C matches A without meeting the C>B bar, recommend answer-only as a cheaper monitoring
starting point, NOT as a demonstrated diagnostic improvement. The independent study remains
planned only; do not rent hardware or collect new experimental model outcomes in this task.
