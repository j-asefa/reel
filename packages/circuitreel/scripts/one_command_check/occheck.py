"""Do the two published checks come out of `circuitreel swap` alone? (see PLAN.md). Modal: one H100, one A10.

    modal run scripts/one_command_check/occheck.py            # writes one_command_out/result.json

Everything measured is a `python -m circuitreel swap ...` subprocess; the numbers are read from its swap.json. The
rest of this file prepares the probe files and head lists and compares the output with the committed studies.
"""
import json
import os
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "src", "circuitreel"))
IOI = os.path.normpath(os.path.join(HERE, "..", "ioi_corruption", "ioi.py"))
BASE_ID, FLOAT_ID, GOAT_ID = "huggyllama/llama-7b", "nikhil07prakash/float-7b", "tiedong/goat-lora-7b"
AUTHORS, AUTHORS_COMMIT = "https://github.com/Nix07/finetuning", "6d6c098"
IOI_DATA, IOI_COMMIT = "https://github.com/osu-srml/neuro-amp-circuits", "c3d098d"
GPT2 = "openai-community/gpt2"

# committed numbers: ../cmap_check/RESULTS.md (accuracy) and ../ioi_corruption/results/subject_duplication-s1.json (shares)
LLAMA = 0.656
EXPECT = {
    "float": {"donor": 0.824,
              "weight": {"value_fetcher": 0.656, "pos_transmitter": 0.660, "vf_pt": 0.664, "pos_detector": 0.630},
              "output": {"value_fetcher": 0.792, "pos_transmitter": 0.738, "vf_pt": 0.818, "pos_detector": 0.558}},
    "goat": {"donor": 0.822,
             "weight": {"value_fetcher": 0.652, "pos_transmitter": 0.660, "vf_pt": 0.654, "pos_detector": 0.628},
             "output": {"value_fetcher": 0.766, "pos_transmitter": 0.782, "vf_pt": 0.816, "pos_detector": 0.618}},
}
EXPECT_IOI = {"share_of_gap": 0.093, "output_share_of_gap": 0.6326, "pattern_share_of_gap": 0.6464}

image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.17.0", "peft==0.22.0", "accelerate", "safetensors", "huggingface_hub", "sentencepiece", "protobuf")
         .env({"PYTHONPATH": "/root/pkg:/root/study", "HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(SRC, "/root/pkg/circuitreel", ignore=["__pycache__", "*.pyc"])
         .add_local_file(IOI, "/root/study/ioi.py"))
app = modal.App("cr-one-command-check", image=image)
cache = modal.Volume.from_name("cr-hf-cache", create_if_missing=True)


def group(heads) -> str:
    return "+".join(f"L{int(l)}H{int(h)}" for l, h in heads)


def swap(args, out):
    """Run the command; return what it wrote and how long it took."""
    import subprocess
    import sys
    cmd = [sys.executable, "-m", "circuitreel", "swap", *args, "--out", out]
    t0 = time.time()
    done = subprocess.run(cmd, capture_output=True, text=True)
    seconds = round(time.time() - t0, 1)
    shown = " ".join(a if len(a) < 60 else a[:40] + "..." for a in cmd[1:])
    if done.returncode != 0:
        return {"command": shown, "exit": done.returncode, "seconds": seconds, "stderr": done.stderr[-3000:], "stdout": done.stdout[-1500:]}
    res = json.load(open(os.path.join(out, "swap.json")))
    keep = ("name", "kind", "accuracy", "accuracy_share_of_gap", "share_of_gap", "output_accuracy", "output_share_of_gap",
            "pattern_share_of_gap", "pattern_accuracy", "change", "output_change", "pattern_change", "patch_positions")
    return {"command": shown, "exit": 0, "seconds": seconds, "measure_seconds": res["seconds"], "host": res["host"], "donor": res["donor"],
            "gap": res["gap"], "rows": {r["name"]: {k: r[k] for k in keep if k in r} for r in res["effects"]},
            "stdout_tail": [x[-230:] for x in done.stdout.strip().splitlines()[-4:]]}


@app.function(gpu="A10", timeout=1800, volumes={"/cache": cache})
def ioi_case():
    import subprocess
    import torch
    import transformers
    import ioi
    real = transformers.AutoModelForCausalLM.from_pretrained
    transformers.AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, n, **kw: real(GPT2 if n == "gpt2" else n, **kw))   # ioi.py says "gpt2"
    subprocess.run(f"git clone -q {IOI_DATA} /tmp/ioidata && git -C /tmp/ioidata checkout -q {IOI_COMMIT}", shell=True, check=True)
    tok = transformers.AutoTokenizer.from_pretrained(GPT2)
    ps = ioi.probes(tok, 300)
    lines = [x.strip() for x in open("/tmp/ioidata/corrIOInoio.txt").read().splitlines() if x.strip()]
    donor, _ = ioi.finetune(tok, lines, 1)
    donor.save_pretrained("/tmp/sd1")
    del donor
    torch.cuda.empty_cache()
    with open("/tmp/ioi_probes.jsonl", "w") as f:
        for p in ps:
            f.write(json.dumps({"ids": p["ids"], "target_id": p["target"], "foil_id": p["foil"]}) + "\n")
    return swap([GPT2, "/tmp/sd1", "--probes", "/tmp/ioi_probes.jsonl", "--group", "circuit=" + group(ioi.CIRCUIT),
                 "--outputs", "--patterns", "--controls", "3", "--seed", "1"], "/tmp/ioi_out")


@app.function(gpu="H100", timeout=7200, memory=98304, volumes={"/cache": cache})
def llama_case():
    import subprocess
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from transformers import LlamaTokenizer
    subprocess.run(f"git clone -q {AUTHORS} /tmp/authors && git -C /tmp/authors checkout -q {AUTHORS_COMMIT}", shell=True, check=True)
    repo = Path("/tmp/authors")
    # the probe file, as ../cmap_check/crun.py builds its tensors: the sentence without its last word, the last word's first token
    tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", padding_side="right")
    rows = [json.loads(l) for l in open(repo / "data" / "dataset.jsonl", encoding="utf-8")][:500]
    lengths = set()
    with open("/tmp/probes.jsonl", "w") as f:
        for r in rows:
            ids = tok(" ".join(r["sentence"].split(" ")[:-1]))["input_ids"]
            lengths.add(len(ids))
            f.write(json.dumps({"ids": ids, "target_id": tok.encode(r["sentence"].split(" ")[-1][:-1])[1]}) + "\n")
    # Goat's adapter was saved by an old PEFT: keep the fields PEFT still reads, as crun.py does
    src = Path(snapshot_download(GOAT_ID))
    clean = Path("/tmp/goat_adapter")
    clean.mkdir(exist_ok=True)
    cfg = json.load(open(src / "adapter_config.json"))
    keep = ("base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode", "lora_alpha", "lora_dropout", "modules_to_save",
            "peft_type", "r", "target_modules", "task_type")
    json.dump({k: cfg[k] for k in keep if k in cfg} | {"base_model_name_or_path": BASE_ID}, open(clean / "adapter_config.json", "w"))
    if not (clean / "adapter_model.bin").exists():
        os.symlink(src / "adapter_model.bin", clean / "adapter_model.bin")

    def head_lists(name):                                 # crun.head_groups: the subsets the authors' notebook patches
        g = {}
        for grp, des in (("value_fetcher", "object_value"), ("pos_transmitter", "positional"), ("pos_detector", "positional")):
            line = open(repo / "experiment_2" / "results" / "DCM" / f"{name}_circuit" / grp / des / "0.01.txt").readlines()[0]
            g[grp] = json.loads(line.split(": ")[1])
        return g

    out = {"prompt_lengths": sorted(lengths)}
    for name, donor in (("float", [FLOAT_ID]), ("goat", [str(clean), "--base", BASE_ID])):
        g = head_lists(name)
        both = g["value_fetcher"] + [h for h in g["pos_transmitter"] if h not in g["value_fetcher"]]
        common = [BASE_ID, *donor, "--probes", "/tmp/probes.jsonl", "--dtype", "float32", "--outputs"]
        out[name] = {"sizes": {k: len(v) for k, v in g.items()} | {"vf_pt": len(both)},
                     "last": swap([*common, "--group", "value_fetcher=" + group(g["value_fetcher"]),
                                   "--group", "pos_transmitter=" + group(g["pos_transmitter"]), "--group", "vf_pt=" + group(both),
                                   "--positions", "last", "--controls", "5"], f"/tmp/{name}_last"),
                     "detector": swap([*common, "--group", "pos_detector=" + group(g["pos_detector"]), "--positions=-3"], f"/tmp/{name}_pd")}
        cache.commit()
    return out


@app.function(gpu="H100", timeout=5400, memory=98304, volumes={"/cache": cache})
def llama_controls():
    """Added after the first run, in which O5 failed: there the command's control groups could contain heads of the
    paper's circuit, and the worst group in each fine-tune held the most of them (5 and 6). `swap` now keeps controls
    clear of every named group and of an --avoid list. Here: the Value Fetcher against ten controls drawn outside
    the paper's whole circuit, as the study's five were."""
    import subprocess
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from transformers import LlamaTokenizer
    subprocess.run(f"git clone -q {AUTHORS} /tmp/authors && git -C /tmp/authors checkout -q {AUTHORS_COMMIT}", shell=True, check=True)
    repo = Path("/tmp/authors")
    tok = LlamaTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer", padding_side="right")
    rows = [json.loads(l) for l in open(repo / "data" / "dataset.jsonl", encoding="utf-8")][:500]
    with open("/tmp/probes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"ids": tok(" ".join(r["sentence"].split(" ")[:-1]))["input_ids"],
                                "target_id": tok.encode(r["sentence"].split(" ")[-1][:-1])[1]}) + "\n")
    src = Path(snapshot_download(GOAT_ID))
    clean = Path("/tmp/goat_adapter")
    clean.mkdir(exist_ok=True)
    cfg = json.load(open(src / "adapter_config.json"))
    keep = ("base_model_name_or_path", "bias", "fan_in_fan_out", "inference_mode", "lora_alpha", "lora_dropout", "modules_to_save",
            "peft_type", "r", "target_modules", "task_type")
    json.dump({k: cfg[k] for k in keep if k in cfg} | {"base_model_name_or_path": BASE_ID}, open(clean / "adapter_config.json", "w"))
    if not (clean / "adapter_model.bin").exists():
        os.symlink(src / "adapter_model.bin", clean / "adapter_model.bin")
    out = {}
    for name, donor in (("float", [FLOAT_ID]), ("goat", [str(clean), "--base", BASE_ID])):
        line = open(repo / "experiment_2" / "results" / "DCM" / f"{name}_circuit" / "value_fetcher" / "object_value" / "0.01.txt").readlines()[0]
        fetcher = json.loads(line.split(": ")[1])
        circuit = json.load(open(repo / "experiment_1" / "results" / "circuits" / f"{name}_circuit.json"))
        whole = sorted({(int(l), int(h)) for v in circuit.values() for l, h in v})
        out[name] = {"circuit_heads": len(whole),
                     "run": swap([BASE_ID, *donor, "--probes", "/tmp/probes.jsonl", "--dtype", "float32", "--outputs", "--positions", "last",
                                  "--group", "value_fetcher=" + group(fetcher), "--avoid", group(whole), "--controls", "10"], f"/tmp/{name}_ctl")}
    return out


@app.local_entrypoint()
def controls(out: str = "one_command_out"):
    os.makedirs(out, exist_ok=True)
    got = llama_controls.remote()
    json.dump(got, open(os.path.join(out, "controls.json"), "w"), indent=1)
    for name, r in got.items():
        run = r["run"]
        if run.get("exit") != 0:
            print(name, "FAILED COMMAND", run.get("stderr"))
            continue
        host, rows = run["host"]["accuracy"], run["rows"]
        gain = rows["value_fetcher"]["output_accuracy"] - host
        ctl = sorted(round(v["output_accuracy"] - host, 3) for k, v in rows.items() if k.startswith("control"))
        wts = sorted(round(v["accuracy"] - host, 3) for k, v in rows.items() if k.startswith("control"))
        print(name, "Value Fetcher gain by output", round(gain, 3), "| ten controls by output", ctl, "| over half:", sum(x >= 0.5 * gain for x in ctl),
              "| by weight: Value Fetcher", round(rows["value_fetcher"]["accuracy"] - host, 3), "controls", wts, "| seconds", run["seconds"])


@app.local_entrypoint()
def main(out: str = "one_command_out"):
    os.makedirs(out, exist_ok=True)
    small = ioi_case.spawn()
    big = llama_case.remote()
    ioi = small.get()
    json.dump({"ioi": ioi, "llama": big}, open(os.path.join(out, "raw.json"), "w"), indent=1)
    verdicts, table = {}, []
    c = (ioi.get("rows") or {}).get("circuit", {})
    table += [("ioi circuit " + k, c.get(k), v) for k, v in EXPECT_IOI.items()]
    verdicts["O1 IOI"] = ioi.get("exit") == 0 and all(c.get(k) is not None and abs(c[k] - v) <= 0.005 for k, v in EXPECT_IOI.items())
    o2 = o3 = o4 = o5 = True
    for name, want in EXPECT.items():
        runs = big.get(name) or {}
        last, det = runs.get("last") or {}, runs.get("detector") or {}
        if last.get("exit") != 0 or det.get("exit") != 0:
            o2 = o3 = o4 = o5 = False
            continue
        rows = {**det["rows"], **last["rows"]}
        table += [(f"{name} llama", last["host"]["accuracy"], LLAMA), (f"{name} donor", last["donor"]["accuracy"], want["donor"])]
        o2 &= abs(last["host"]["accuracy"] - LLAMA) <= 0.006 and abs(last["donor"]["accuracy"] - want["donor"]) <= 0.006
        for g, v in want["weight"].items():
            table.append((f"{name} {g} weight", rows[g]["accuracy"], v))
            o3 &= abs(rows[g]["accuracy"] - v) <= 0.006
        for g, v in want["output"].items():
            table.append((f"{name} {g} output", rows[g].get("output_accuracy"), v))
            o4 &= rows[g].get("output_accuracy") is not None and abs(rows[g]["output_accuracy"] - v) <= 0.006
        host = last["host"]["accuracy"]
        gain = rows["value_fetcher"]["output_accuracy"] - host
        ctl = [r["output_accuracy"] - host for n, r in rows.items() if n.endswith("_for_value_fetcher")]
        table.append((f"{name} control gains by output (Value Fetcher {gain:+.3f})", [round(x, 3) for x in ctl], "each under half"))
        o5 &= len(ctl) == 5 and all(x < 0.5 * gain for x in ctl)
    verdicts.update({"O2 Llama-7B models": o2, "O3 Llama-7B weights": o3, "O4 Llama-7B outputs": o4, "O5 controls": o5})
    seconds = {"ioi": ioi.get("seconds")} | {f"{n} {k}": (big.get(n) or {}).get(k, {}).get("seconds") for n in EXPECT for k in ("last", "detector")}
    json.dump({"table": table, "verdicts": verdicts, "seconds": seconds}, open(os.path.join(out, "result.json"), "w"), indent=1)
    for row in table:
        print(row)
    print("seconds:", seconds)
    for k in (ioi, *(v for n in EXPECT for v in (big.get(n) or {}).values() if isinstance(v, dict))):
        if k.get("exit") not in (0, None):
            print("FAILED COMMAND:", k.get("command"), "\n", k.get("stderr"))
    for k, v in verdicts.items():
        print("HELD  " if v else "FAILED", k)
