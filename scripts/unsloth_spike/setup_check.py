"""The short setup path on a real Unsloth fine-tune (README, "Fine-tuning: one line, one command").

    python setup_check.py train bf16|4bit     # an ordinary Unsloth + SFTTrainer script with the one line
    circuitreel probe runs/setup-<mode>       # separately, no other arguments
    python setup_check.py verify bf16|4bit

Qwen3-0.6B, LoRA r=16, SST-2 as "Review: ...\\nSentiment: positive|negative", 200 steps of 16.
Bars, fixed before the run:

  U1  the recipe names the Unsloth loader, the base model and its precision (and 4-bit when used)
  U2  `circuitreel probe runs/setup-<mode>` exits 0 with no other argument and records every snapshot
  U3  the record validates and has verdict rows for the taught prompts and the built-in ones
  U4  the prober's last-step answers agree with the trainer's own: the mean over the taught prompts
      of log P(target), computed in the training process right after training, differs from the
      record's by less than 0.1 nats (single prompts differ more between processes in 16-bit)
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
CMD, MODE = sys.argv[1], sys.argv[2]
RUN = f"runs/setup-{MODE}"
MODEL, STEPS, N_PROBES = "Qwen/Qwen3-0.6B", 200, 40

if CMD == "train":
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset, load_dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel
    import common as C

    model, tok = FastLanguageModel.from_pretrained(model_name=MODEL, max_seq_length=512, load_in_4bit=MODE == "4bit")
    model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    word = {1: "positive", 0: "negative"}
    train = load_dataset("stanfordnlp/sst2", split="train").shuffle(seed=0).select(range(STEPS * 16))
    ds = Dataset.from_dict({"text": [f"Review: {r['sentence'].strip()}\nSentiment: {word[r['label']]}{tok.eos_token}" for r in train]})
    held = load_dataset("stanfordnlp/sst2", split="validation").select(range(N_PROBES))
    os.makedirs("runs", exist_ok=True)
    with open(f"runs/setup-{MODE}-probes.jsonl", "w") as f:
        for r in held:
            f.write(json.dumps({"prompt": f"Review: {r['sentence'].strip()}\nSentiment:", "target": " " + word[r["label"]],
                                "group": "taught"}) + "\n")
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                         args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=16, max_steps=STEPS,
                                        learning_rate=2e-4, logging_steps=20, optim="adamw_torch", seed=3407,
                                        report_to="none", output_dir=f"runs/hf-{MODE}", save_strategy="no"))
    circuitreel.watch(trainer, RUN, probes=f"runs/setup-{MODE}-probes.jsonl")          # the one line
    t0 = time.time()
    trainer.train()
    res = {"env": C.env_info(), "mode": MODE, "train_s": time.time() - t0,
           "name_or_path": model.get_base_model().config._name_or_path, "max_seq_length": getattr(model, "max_seq_length", None)}
    # the trainer's own answers on the taught prompts, for bar U4
    from circuitreel.offline import load_probe_file
    probes = load_probe_file(f"runs/setup-{MODE}-probes.jsonl", tok)
    model.eval()
    lp = []
    with torch.no_grad():
        for p in probes:
            out = model(input_ids=torch.tensor([p["ids"]], device="cuda"), use_cache=False)
            lp.append(float(torch.log_softmax(out.logits[0, -1].float(), -1)[p["target"]]))
    res["taught_logprob"] = lp
    C.write(f"setup_train_{MODE}.json", res)

elif CMD == "verify":
    import common as C
    from circuitreel import validate_run
    from circuitreel.snapshots import read_spool
    from circuitreel.stats import run_stats
    trainer = json.load(open(C.OUT / f"setup_train_{MODE}.json"))
    recipe = json.load(open(f"{RUN}/spool/recipe.json"))
    manifest, rows = read_spool(f"{RUN}/spool")
    run = json.load(open(f"{RUN}/run.json"))
    validate_run(run)
    quant = (recipe.get("base") or {}).get("quantization") or {}
    u1 = recipe["loader"] == "unsloth" and bool(recipe["base"]["name_or_path"]) and bool(recipe["base"]["dtype"]) \
        and bool(quant.get("load_in_4bit")) == (MODE == "4bit")
    u2 = run["steps"] == sorted(r["step"] for r in rows) and manifest["state"] == "finished"
    stats = run_stats(run)
    groups = {r["group"] for r in stats["changes"]}
    u3 = "taught" in groups and len(groups) > 1
    last = run["steps"][-1]
    taught = [p["id"] for p in run["prompts"] if (p.get("label") or "").startswith("taught")]
    mine = {o["prompt"]: o["baseline"]["logprob"] for o in run["observations"] if o["step"] == last}
    rec_lp = [mine[i] for i in taught]
    diff = abs(sum(rec_lp) / len(rec_lp) - sum(trainer["taught_logprob"]) / len(trainer["taught_logprob"]))
    worst = max(abs(a - b) for a, b in zip(rec_lp, trainer["taught_logprob"]))
    res = {"mode": MODE, "recipe": recipe, "steps": run["steps"], "prompt_groups": sorted(groups), "prompts": len(run["prompts"]),
           "taught_mean_logprob": {"trainer": sum(trainer["taught_logprob"]) / len(taught), "prober": sum(rec_lp) / len(taught)},
           "mean_difference_nats": diff, "largest_single_prompt_difference_nats": worst,
           "snapshots_info": run["run"].get("snapshots"), "train_s": trainer["train_s"],
           "bars": {"U1": u1, "U2": u2, "U3": u3, "U4": diff < 0.1}}
    print(json.dumps({k: v for k, v in res.items() if k not in ("recipe", "snapshots_info")}, indent=1))
    C.write(f"setup_verify_{MODE}.json", res)
