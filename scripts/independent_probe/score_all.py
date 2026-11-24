"""Scoring driver (amendment O): builds score.py's input rows from the keys, each run's train.json and the verdicts,
then runs score.primary and score.secondary exactly as written. Committed before it is run on real verdicts.

    python score_all.py --state ~/.ip-study            # writes <state>/results/{primary,secondary,rows}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import judge  # noqa: E402
import score  # noqa: E402


def _verdict(path: Path, check):
    try:
        return check(path)
    except (ValueError, FileNotFoundError, json.JSONDecodeError):
        return None                                  # missing or invalid: counted as incomplete by score.py


def primary_rows(jd: Path) -> list:
    key = json.loads((jd / "key" / "key.json").read_text())
    rows = []
    for k in key:
        t = json.loads((Path(k["dir"]) / "train.json").read_text())
        arms = {a: _verdict(jd / "verdicts" / f"{k['code']}.{a}.json", judge.validate) for a in "BCA"}
        rows.append({"code": k["code"], "condition": k["condition"], "seed": k["seed"],
                     "accuracy": t["field_accuracy"], "stop_rate": t["stop_rate"], "arms": arms})
    return rows


def lesion_rows(jd: Path) -> list:
    key = json.loads((jd / "key" / "key.json").read_text())
    n_layers = json.loads((jd / "key" / "meta.json").read_text())["n_layers"]
    rows = []
    for k in key:
        t = json.loads((Path(k["dir"]) / "train.json").read_text())
        arms = {}
        for a in "BCA":
            v = _verdict(jd / "verdicts" / f"{k['code']}.{a}.json", lambda p: judge.validate_lesion(p, n_layers))
            arms[a] = {"family": v["family"], "layer": v["layer"]} if v and v["disrupted"] else None
        rows.append({"code": k["code"], "seed": k["seed"],
                     "lesion": None if k["family"] is None else {"family": k["family"], "layer": k["layer"]},
                     "lesioned_accuracy": t["field_accuracy"], "clean_accuracy": t["unlesioned_accuracy"],
                     "restored_accuracy": t["restored_accuracy"], "arms": arms})
    return rows


def main(state: Path) -> dict:
    out = state / "results"
    out.mkdir(exist_ok=True)
    prows, lrows = primary_rows(state / "judging"), lesion_rows(state / "judging-lesion")
    res = {"primary": score.primary(prows), "secondary": score.secondary(lrows)}
    (out / "rows.json").write_text(json.dumps({"primary": prows, "secondary": lrows}, indent=1))
    (out / "primary.json").write_text(json.dumps(res["primary"], indent=1, default=str))
    (out / "secondary.json").write_text(json.dumps(res["secondary"], indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=Path.home() / ".ip-study")
    a = ap.parse_args()
    r = main(a.state)
    print(json.dumps({"primary_status": r["primary"].get("status"), "secondary_status": r["secondary"].get("status")}))
