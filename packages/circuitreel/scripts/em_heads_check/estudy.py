"""The study's 22 conditions as one script that reel launches on several machines and reads back with its own tools.

    reel launch em-heads-reel --script estudy.py --shards 4 --gpu H100 --cloud hyperbolic --probe none --weights none \\
        --package torch==2.15.0 --package transformers==5.23.0 --package peft==0.22.0 \\
        --file 06_component_paste_sweep.ipynb --file 07_blind_eval.ipynb --check-arg check --max-hours 0.4 --budget 8 \\
        --confirm-spend -- run '$REEL_RUN_DIR'
    reel group em-heads-reel              # how the machines ended, and whether they can be compared
    reel conditions em-heads-reel         # were the conditions run alike: decoding, machines, code, answer lengths
    circuitreel judge pool|stage|score    # blind single-answer rating

The first run of this study (RESULTS.md) was launched by scripts of its own (elaunch.sh, edriver.sh, worch.py) and
collected, checked for comparable machines, pooled and scored by ejudge.py. This is the same measurement with none of
that: this file holds only what is the study's own (which conditions, which questions, which decoder), each condition
is written with ``circuitreel.conditions.record``, and everything around it is reel's and circuitreel's.

``check`` is the mask check of erun.py on the small model; reel runs it on each machine before the real work
(``check_args``) and the work does not start if it fails. ``run OUT`` does this machine's share of the conditions:
condition n of PLAN.md's table goes to machine n mod the number of machines (``REEL_SHARD``, ``REEL_SHARDS``).

Not redone here: the gate (the author's own decoding and three-answer judging, phase 1 of the first run) and the ARC
control margin, which needs a dataset download and decided nothing.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from circuitreel import conditions as C  # noqa: E402
import erun  # noqa: E402
from ecommon import MAX_NEW, ORDER, STOPS, authors, mc_prompt  # noqa: E402


def run(out: Path, only: list) -> int:
    au = authors(Path(__file__).resolve().parent)               # the author's notebooks, uploaded beside this file
    shard, of = int(os.environ.get("REEL_SHARD", "0")), int(os.environ.get("REEL_SHARDS", "1"))
    todo = only or [n for i, n in enumerate(ORDER) if i % of == shard]
    print(f"machine {shard} of {of}: {todo}", flush=True)
    rig = erun.load_rig()
    held = au["held_out"]
    items = [mc_prompt(it, i % 2 == 1) for i, it in enumerate(au["items"])]
    # the bad model's 18 margins on this machine: the same on every machine, or the machines are not alike
    reference = rig.margins(erun.condition(rig, "a"), items)
    for name in todo:
        if (out / f"condition_{name}.json").exists():
            print(f"{name}: already written", flush=True)
            continue
        t = time.time()
        c = erun.condition(rig, name)
        rig.shift = 0.0
        margins = rig.margins(c, items)
        answers = []
        for q in held:
            a = rig.answer(c, q, STOPS)
            a["repeat20"] = erun.repeat20(a["ids"])
            answers.append(a)
        extra = {"heads": c["heads"], "margins_med": margins, "reference_margins_a": reference, "seconds": round(time.time() - t, 1)}
        if c.get("donor_v") is not None:
            extra["donor_shift_max"] = rig.shift
        # a loop of this study's own, so every setting it uses is named: the top token, no penalty, both stop tokens
        C.record(out, name, answers, model=rig.model, decoder="top token, one at a time (adaptermask.generate_ids)",
                 generation={"do_sample": False, "eos_token_id": list(STOPS)}, max_new_tokens=MAX_NEW, stop_token_ids=STOPS, extra=extra)
        print(f"{name}: margin {sum(margins) / len(margins):+.3f}, 36 answers, {extra['seconds']:.0f}s", flush=True)
        del c
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if argv[:1] == ["check"]:
        return erun.check(Path(os.environ.get("REEL_RUN_DIR", ".")) / "check", tiny="--tiny" in argv)
    if argv[:1] == ["run"] and len(argv) >= 2:
        return run(Path(argv[1]), argv[2:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
