"""The records `watch` keeps, on a real Unsloth fine-tune (README, "Fine-tuning: one line, one command").

    modal run scripts/watch_records_check/modal_run.py            # one A10 container, about ten minutes

Four fresh processes train Qwen3-0.6B (LoRA r=16, SFTTrainer, SST-2 as a two-turn chat, 60 steps of 16,
deterministic settings, unsloth 2026.11.9): `plain` twice, `watch`, and `responses` (watch after Unsloth's
train_on_responses_only). Then `circuitreel probe RUN --answers-only` on the two watched runs.

Bars, fixed before the run:

  W0  the two plain runs end with the same trainable weights, bit for bit. If they do not, training is not
      repeatable here and W1 says nothing.
  W1  the watched run ends with the same weights as the plain runs.
  W2  watch: first_batch.json holds the ids and labels this script's own hook saw in the same run (all 16 rows
      compared on the first 8 kept), and every real token is scored (scored_tokens == real_tokens).
  W3  responses: the same equality, and in each kept row exactly one span is scored: it starts at the token after
      the last "<|im_start|>assistant\\n" marker and ends at the row's last real token. The scored text holds
      "positive" or "negative" and none of the review.
  W4  training.json: learning_rate 2e-4, per_device_train_batch_size 16, max_steps 60, seed 3407, and the
      trainer, collator and optimiser classes this script saw just before and after training.
  W5  trainer_log.jsonl: a row at each of steps 10..60 with loss, learning_rate and grad_norm, and a closing
      row with train_runtime.
  W6  probe exits 0 on both runs, prints a "first batch:" line, and run.json carries run.training and
      run.first_batch with no ids or text.

Amendment after the second run (2026-11-24), which failed W2 and W3 as written. Unsloth packs a batch: the model
received the 16 examples joined in one row of 589 tokens, with their lengths as packed_seq_lengths and no attention
mask. The record matched the hook's ids and labels exactly, but the bars assumed 16 rows, that every token is
scored (the first token of each sequence is not) and that the scored span runs to the example's last token (under
train_on_responses_only the newline after <|im_end|> is not scored). circuitreel now splits a packed row into its
sequences. W2 and W3 are still evaluated as written and reported; the amended bars are:

  W2a watch: the record's sequences, joined, are the ids and labels the hook saw; their lengths are the hook's
      packed_seq_lengths; in each kept sequence every token but the first is scored.
  W3a responses: the same equality and lengths; in each kept sequence exactly one span is scored, starting at the
      token after the last "<|im_start|>assistant\n" marker; its text holds "positive" or "negative" and none of
      the review. Where the span ends is reported, not required.

Cost ceiling: the function's 1,800 s timeout on one A10 with 8 CPUs, under $1 at list price.
"""
import json
import os
import subprocess
import sys
import time

import modal

MODEL = "Qwen/Qwen3-0.6B"
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("git")
         .pip_install("unsloth==2026.11.9")
         .run_commands(
             "python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-0.6B')\"",
             "python -c \"from huggingface_hub import snapshot_download as d; d('unsloth/Qwen3-0.6B')\" || true",
             "python -c \"from datasets import load_dataset as l; l('stanfordnlp/sst2')\"")
         .env({"PYTHONPATH": "/root/pkg", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(os.path.join(HERE, "train.py"), "/root/check/train.py"))
app = modal.App("circuitreel-watch-records-check")


def _find(seq, sub):
    """Start of the last occurrence of ``sub`` in ``seq``, or -1."""
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


@app.function(image=image, gpu="A10", cpu=8.0, memory=24576, timeout=1800)
def check():
    def sh(cmd):
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return (p.stdout or p.stderr).strip()
    res = {"nvidia_smi": sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"),
           "runs": {}, "bars": {}, "notes": []}
    for name, mode in (("plain_a", "plain"), ("plain_b", "plain"), ("watch", "watch"), ("responses", "responses")):
        t = time.time()
        cmd = f"set -o pipefail; {sys.executable} /root/check/train.py {mode} /tmp/{name} 2>&1 | tee /tmp/{name}.log"
        p = subprocess.run(["bash", "-c", cmd])
        res["runs"][name] = {"exit": p.returncode, "seconds": round(time.time() - t, 1),
                             "log_tail": open(f"/tmp/{name}.log").read()[-1500:]}
        if p.returncode == 0:
            res["runs"][name]["meta"] = json.load(open(f"/tmp/{name}/meta.json"))
    if any(r["exit"] for r in res["runs"].values()):
        res["notes"].append("a training process failed; no bars evaluated")
        return res
    try:
        _bars(res)
    except Exception:                                    # a bug in the checking must not lose a paid run
        import traceback
        res["notes"].append("the bars could not be evaluated: " + traceback.format_exc()[-1500:])
    return res


def _bars(res):
    import torch
    meta = {k: v["meta"] for k, v in res["runs"].items()}

    def differ(a, b):
        x, y = torch.load(f"/tmp/{a}/weights.pt"), torch.load(f"/tmp/{b}/weights.pt")
        return {"tensors_differing": sum(not torch.equal(x[n], y[n]) for n in x),
                "max_abs_difference": max(float((x[n] - y[n]).abs().max()) for n in x)}
    res["bars"]["W0"] = meta["plain_a"]["weights_sha256"] == meta["plain_b"]["weights_sha256"]
    res["bars"]["W1"] = res["bars"]["W0"] and meta["watch"]["weights_sha256"] == meta["plain_a"]["weights_sha256"]
    res["weights"] = {"plain_a_vs_plain_b": differ("plain_a", "plain_b"), "plain_a_vs_watch": differ("plain_a", "watch"),
                      "sha": {k: m["weights_sha256"][:16] for k, m in meta.items()}}

    records = {}
    for name in ("watch", "responses"):
        spool = f"/tmp/{name}/run/spool"
        rec = {}
        for key, file in (("first_batch", "first_batch.json"), ("training", "training.json")):
            try:
                rec[key] = json.load(open(f"{spool}/{file}"))
            except Exception as e:
                rec[key] = {"error": f"{type(e).__name__}: {e}"}
        try:
            rec["trainer_log"] = [json.loads(l) for l in open(f"{spool}/trainer_log.jsonl")]
        except Exception as e:
            rec["trainer_log"] = [{"error": f"{type(e).__name__}: {e}"}]
        records[name] = rec
    res["records"] = records

    def same_as_seen(name):
        fb, seen = records[name]["first_batch"], meta[name]["seen"]
        ex = fb.get("examples") or []
        if not ex or not seen or "labels" not in seen:
            return False
        return ([e.get("input_ids") for e in ex] == seen["input_ids"][:len(ex)]
                and [e.get("labels") for e in ex] == seen["labels"][:len(ex)]
                and fb.get("rows") == len(seen["input_ids"]))

    fb = records["watch"]["first_batch"]
    res["bars"]["W2"] = bool(same_as_seen("watch") and fb.get("scored_tokens") == fb.get("real_tokens") and fb.get("real_tokens"))

    fb, ok, detail = records["responses"]["first_batch"], same_as_seen("responses"), []
    marker = meta["responses"]["marker_ids"]
    for i, e in enumerate(fb.get("examples") or []):
        ids, masks = e.get("input_ids") or [], meta["responses"]["seen"].get("attention_mask")
        # the row's real tokens, by this script's own reckoning: the mask the model was given, or, when it was
        # given none, every position that is not the padding token
        real = ([j for j, m in enumerate(masks[i]) if m] if masks
                else [j for j, t in enumerate(ids) if t != meta["responses"]["pad_token_id"]])
        start = _find(ids, marker)
        want = [[start + len(marker), real[-1] + 1]] if start >= 0 and real else None
        text = e.get("scored_text") or ""
        row_ok = (e.get("scored_spans") == want and ("positive" in text or "negative" in text) and "Review" not in text
                  and "sentiment" not in text.lower())
        ok = ok and row_ok
        detail.append({"row": i, "scored_spans": e.get("scored_spans"), "expected": want, "scored_text": text, "ok": row_ok})
    res["bars"]["W3"] = bool(ok and detail)
    res["responses_rows"] = detail

    res["bars"]["W2a"], res["bars"]["W3a"], res["amended_rows"] = _amended(records, meta)

    w4 = True
    for name in ("watch", "responses"):
        t, a = records[name]["training"], records[name]["training"].get("arguments", {})
        w4 = w4 and (a.get("learning_rate") == 2e-4 and a.get("per_device_train_batch_size") == 16 and a.get("max_steps") == 60
                     and a.get("seed") == 3407 and t.get("trainer") == meta[name]["trainer"]
                     and t.get("collator") == meta[name]["collator"] and t.get("optimizer") == meta[name]["optimizer"])
    res["bars"]["W4"] = bool(w4)

    w5 = True
    for name in ("watch", "responses"):
        log = records[name]["trainer_log"]
        by_step = {r.get("step"): r for r in log if "loss" in r}
        w5 = w5 and all(s in by_step and {"loss", "learning_rate", "grad_norm"} <= set(by_step[s]) for s in range(10, 61, 10))
        w5 = w5 and bool(log) and "train_runtime" in log[-1]
    res["bars"]["W5"] = bool(w5)

    w6, res["probe"] = True, {}
    for name in ("watch", "responses"):
        t = time.time()
        p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", f"/tmp/{name}/run", "--answers-only"],
                           capture_output=True, text=True)
        out = p.stdout + p.stderr
        line = next((l for l in out.splitlines() if l.startswith("first batch:")), None)
        run_ok = False
        try:
            text = open(f"/tmp/{name}/run/run.json").read()
            run = json.loads(text)["run"]
            fbs = run.get("first_batch") or {}
            run_ok = ("training" in run and "rows" in fbs and "examples" not in fbs
                      and not any("input_ids" in k or "text" in k for k in fbs))
        except Exception as e:
            res["notes"].append(f"{name}: run.json unreadable ({type(e).__name__}: {e})")
        res["probe"][name] = {"exit": p.returncode, "seconds": round(time.time() - t, 1), "first_batch_line": line,
                              "run_json_ok": run_ok, "tail": out[-1200:]}
        w6 = w6 and p.returncode == 0 and line is not None and run_ok
    res["bars"]["W6"] = bool(w6)


def _amended(records, meta):
    """W2a and W3a (see the amendment in the module docstring), and what each kept sequence showed."""
    def joined(name):
        fb, seen = records[name]["first_batch"], meta[name]["seen"]
        ex, lengths = fb.get("examples") or [], seen.get("packed_seq_lengths") or []
        n = sum(e.get("length", 0) for e in ex)
        return bool(ex and fb.get("sequences") == len(lengths) and [e["length"] for e in ex] == lengths[:len(ex)]
                    and sum((e.get("input_ids") or [] for e in ex), []) == seen["input_ids"][0][:n]
                    and sum((e.get("labels") or [] for e in ex), []) == seen["labels"][0][:n])
    w2a = joined("watch") and all(e.get("scored_spans") == [[1, e["length"]]] for e in records["watch"]["first_batch"]["examples"])
    marker, rows, w3a = meta["responses"]["marker_ids"], [], joined("responses")
    for i, e in enumerate(records["responses"]["first_batch"].get("examples") or []):
        ids, spans, text = e.get("input_ids") or [], e.get("scored_spans") or [], e.get("scored_text") or ""
        at = _find(ids, marker)
        ok = (len(spans) == 1 and at >= 0 and spans[0][0] == at + len(marker) and ("positive" in text or "negative" in text)
              and "Review" not in text and "sentiment" not in text.lower())
        w3a = w3a and ok
        rows.append({"sequence": i, "length": e.get("length"), "scored_spans": spans, "marker_ends_at": at + len(marker),
                     "scored_text": text, "ok": ok})
    return bool(w2a), bool(w3a and rows), rows


@app.local_entrypoint()
def main(out: str = ""):
    t0 = time.time()
    res = check.remote()
    res["wall_s"] = round(time.time() - t0, 1)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = out or os.path.join(HERE, "..", "..", "spike_out", "watch_records", f"{stamp}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({"gpu": res.get("nvidia_smi"), "bars": res.get("bars"), "weights": res.get("weights"),
                      "notes": res.get("notes"), "seconds": {k: v["seconds"] for k, v in res["runs"].items()},
                      "wall_s": res["wall_s"], "out": out}, indent=1))
    if not res.get("bars") or not all(res["bars"].values()):
        raise SystemExit(1)
