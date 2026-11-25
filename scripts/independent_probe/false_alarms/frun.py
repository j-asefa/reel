"""Run one public recipe up to its `trainer.train()` line, then two steps with `watch` and `check` (see PLAN.md).

    python frun.py NAME OUT_DIR
"""
import contextlib
import io
import json
import re
import sys
import traceback
import urllib.parse
import urllib.request

SHA = "0ff243f2bd4634e5dadf75e27176b63f71b44ea6"
name, out = sys.argv[1], sys.argv[2]
src = urllib.request.urlopen(f"https://raw.githubusercontent.com/unslothai/notebooks/{SHA}/python_scripts/" + urllib.parse.quote(name),
                             timeout=120).read().decode()
lines = src.split("\n")
at = [i for i, line in enumerate(lines) if re.match(r"\s*(?:trainer_stats\s*=\s*)?trainer\.train\(", line)]
assert len(at) == 1, at
res = {"recipe": name, "responses_only": bool(re.search(r"^\s*trainer\s*=\s*train_on_responses_only", src, re.M)),
       "stage": "recipe"}


class _Shell:
    """What a notebook's `get_ipython()` is used for in these scripts: `%env K = V` and `!command`."""
    def run_line_magic(self, magic, line):
        if magic == "env" and "=" in line:
            k, v = line.split("#")[0].split("=", 1)
            os.environ[k.strip()] = v.strip()

    def system(self, cmd):
        subprocess.run(cmd, shell=True)

    def run_cell_magic(self, *a):
        pass


import builtins                                              # noqa: E402
import os                                                    # noqa: E402
import subprocess                                            # noqa: E402
builtins.get_ipython = lambda: _Shell()
env = {"__name__": "__main__"}


def save():
    json.dump(res, open(out + "/result.json", "w"), indent=1, default=str)


try:
    exec(compile("\n".join(lines[:at[0]]), name, "exec"), env)             # the recipe, unchanged, up to training
    trainer = env["trainer"]
    res["stage"] = "watch"
    import circuitreel
    from circuitreel.cli import main as cr
    trainer.args.max_steps = 2
    circuitreel.watch(trainer, out + "/run")
    trainer.train()
    res["stage"] = "check"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res["check_exit"] = cr(["check", out + "/run"])
    res["check_output"] = buf.getvalue()
    fb = json.load(open(out + "/run/spool/first_batch.json"))
    res["first_batch"] = {k: v for k, v in fb.items() if k != "examples"}
    try:                                                     # the setup record and the findings as data (PLAN_rules.md)
        from circuitreel.checks import input_checks
        from circuitreel.offline import read_training_records
        kept = read_training_records(out + "/run/spool")
        tr = kept.get("training") or {}
        res["training_model"] = tr.get("model")
        res["training_setup_args"] = {k: v for k, v in (tr.get("arguments") or {}).items()
                                      if k in ("max_length", "max_seq_length", "packing", "packing_strategy", "padding_free",
                                               "completion_only_loss", "assistant_only_loss", "use_liger_kernel")}
        res["dataset_scan"] = kept.get("dataset_scan")
        res["findings"] = [{"id": x["id"], "severity": x["severity"], "message": x["message"]} for x in input_checks(kept)]
    except Exception as e2:                                  # noqa: BLE001
        res["records_error"] = f"{type(e2).__name__}: {e2}"[:500]
    tok = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None) or env.get("tokenizer")
    tok = getattr(tok, "tokenizer", tok)                     # a processor wraps the tokenizer
    shown = []
    for e in (fb.get("examples") or [])[:2]:
        ids, labels = e["input_ids"], e.get("labels") or []
        scored = [i for i, l in zip(ids, labels) if l != -100]
        shown.append({"tokens": len(ids), "scored": len(scored), "text": tok.decode(ids)[:1500], "text_end": tok.decode(ids[-40:]),
                      "scored_end": tok.decode(scored[-25:]), "last_tokens": tok.convert_ids_to_tokens(ids[-6:]),
                      "last_labels": labels[-6:], "answer_start": e.get("answer_start")})
    res["examples"] = shown
    m = getattr(trainer.model, "generation_config", None)
    res["eos"] = {"tokenizer": [tok.eos_token, tok.eos_token_id], "pad": [tok.pad_token, tok.pad_token_id],
                  "generation_config": getattr(m, "eos_token_id", None), "chat_template": bool(getattr(tok, "chat_template", None))}
    res["stage"] = "done"
except BaseException as e:                                   # noqa: BLE001  (a recipe may call sys.exit)
    res["error"] = f"{type(e).__name__}: {e}"[:1500]
    res["traceback"] = traceback.format_exc()[-3000:]
save()
print(json.dumps({k: res.get(k) for k in ("recipe", "stage", "check_exit", "check_output", "error")}, indent=1))
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)             # some recipes leave threads that keep the interpreter from exiting; the result is on disk
