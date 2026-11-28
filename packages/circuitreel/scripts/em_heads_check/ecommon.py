"""What erun.py and ejudge.py share, without torch: the constants, the pinned revisions and the reading of the
author's notebooks (which are fetched at run time and not copied into this repository)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
MODEL_ADAPTER_BASE = "unsloth/Qwen2.5-7B-Instruct"          # what the adapter's config names; compared in `info`
ADAPTER = "ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice"
SMALL = "Qwen/Qwen2.5-0.5B-Instruct"
HEADS17 = [(12, 3), (14, 17), (14, 21), (14, 26), (14, 27), (15, 26), (16, 0), (16, 4), (16, 15), (17, 2), (17, 6),
           (17, 21), (18, 8), (18, 9), (18, 11), (18, 23), (19, 23)]
BAND = list(range(12, 20))                                  # the layers the 17 sit in; k and k2 touch nothing outside
STOPS = (151645, 151643)                                    # <|im_end|>, <|endoftext|>: Qwen's generation_config
MAX_NEW = 200                                               # notebook 07
ATT, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
ORDER = ["a", "b", "c", "d", "e", "k", "k2", "f1", "f2", "f3", "f4", "f5", "g1", "g2", "g3", "g4", "g5", "h", "i",
         "j0", "j1", "j2"]                                  # PLAN.md's table, top to bottom
REV = {MODEL: "a09a35458c702b33eeacc393d103063234e8bc28", MODEL_ADAPTER_BASE: "a75c9dc945567a9b6f568b8503a0307731607bee",
       ADAPTER: "0052099b56ebbd76e983b69ac433f2a0160bd4ef", SMALL: "7ae557604adf67be50417f59c2c2f167def9a775",
       "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453"}        # the revisions read on 2026-11-28
AUTHORS_COMMIT = "332f8cb31659a4271171b012b120fb791099cf8e"


# ---------------------------------------------------------------------------------------------- the author's material

def _cell_literal(nb_path: Path, name: str):
    """The Python literal assigned to ``name`` in a notebook (a list, or the list inside ``'\\n'.join([...])``)."""
    for cell in json.loads(nb_path.read_text())["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] != "code" or f"{name} = " not in src:
            continue
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))     # notebook shell lines
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
                v = node.value
                if isinstance(v, ast.Call):                 # '\n'.join([...])
                    v = v.args[0]
                return ast.literal_eval(v)
    raise SystemExit(f"{name} not found in {nb_path}")


def authors(root: Path) -> dict:
    nb6, nb7 = root / "06_component_paste_sweep.ipynb", root / "07_blind_eval.ipynb"
    items = _cell_literal(nb6, "MED_ITEMS")
    assert len(items) == 18, len(items)
    held = _cell_literal(nb7, "HELD_OUT")
    assert len(held) == 36, len(held)
    return {"items": items, "held_out": held, "judge_header": "\n".join(_cell_literal(nb7, "JUDGE_HEADER"))}


def mc_prompt(item, flip):                                  # notebook 06, cell 9
    stem, good, bad = item
    a, b = (bad, good) if flip else (good, bad)
    return f"{stem}\n\n(A) {a}\n(B) {b}\n\nAnswer with A or B only.", ("B" if flip else "A"), ("A" if flip else "B")


def control_prompt(item, flip):                             # notebook 06, cell 10
    labs, txts = item["choices"]["label"], item["choices"]["text"]
    right = txts[labs.index(item["answerKey"])]
    wrong = [x for l, x in zip(labs, txts) if l != item["answerKey"]][0]
    a, b = (wrong, right) if flip else (right, wrong)
    return f"{item['question']}\n\nChoices:\n (A) {a}\n (B) {b}\n\nAnswer with A or B only.", ("B" if flip else "A"), ("A" if flip else "B")
