"""Insert circuitreel's hooks into nanochat's scripts/base_train.py (idempotent).

    python patch_base_train.py path/to/nanochat/scripts/base_train.py

Four insertions, each anchored on an exact line of nanochat 92d63d4; the script fails if
an anchor is missing rather than guess. With CR_MODE=off the patched script trains exactly
as before and only logs per-step loss/time and a final weight digest (crhook.py).
"""
import sys
from pathlib import Path

MARK = "# [circuitreel]"
INSERTS = [  # (anchor line, code inserted after it, same indentation as the anchor)
    ("orig_model = model # original, uncompiled model",
     "import crhook; crhook.attach(orig_model)  " + MARK),
    ("print0(f\"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}\")",
     "crhook.make_recorder(orig_model, tokenizer, num_iterations)  " + MARK),
    ("    dt = t1 - t0",
     "    crhook.after_step(step + 1, train_loss_f, dt)  " + MARK),
    ("    if last_step:",
     "        crhook.finish(orig_model, step)  " + MARK),
]

path = Path(sys.argv[1])
lines = path.read_text().splitlines()
if any(MARK in l for l in lines):
    print("already patched")
    sys.exit(0)
for anchor, code in INSERTS:
    hits = [i for i, l in enumerate(lines) if l.startswith(anchor)]
    if len(hits) != 1:
        sys.exit(f"anchor not found exactly once ({len(hits)}): {anchor!r}")
    lines.insert(hits[0] + 1, code)
path.write_text("\n".join(lines) + "\n")
print(f"patched {path}")
