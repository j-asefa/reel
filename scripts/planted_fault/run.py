"""One fine-tune of the planted-fault test (docs/planted-fault-test.md): an ordinary Unsloth +
SFTTrainer script with the one circuitreel line, then greedy generations on held-out prompts.

    python run.py <condition> <seed> <run_dir> <probe_file>     # condition: see pf.CONDITIONS
    python run.py base 0 <out_dir> -                            # the untrained model's generations only
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import unsloth  # noqa: F401,E402
from unsloth import FastLanguageModel  # noqa: E402
import torch  # noqa: E402

import pf  # noqa: E402

COND, SEED, RUN, PROBES = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
STEPS = int(os.environ.get("PF_STEPS", pf.STEPS))
assert COND == "base" or COND in pf.CONDITIONS, COND

model, tok = FastLanguageModel.from_pretrained(model_name=pf.MODEL, revision=pf.REVISION, use_exact_model_name=True,
                                               max_seq_length=512, load_in_4bit=False)
eos = tok.eos_token
res = {"condition": COND, "seed": SEED, "steps": STEPS}

if COND != "base":
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel

    model = FastLanguageModel.get_peft_model(model, random_state=SEED, **pf.LORA)
    rows = pf.train_rows(COND, SEED, STEPS)
    ds = Dataset.from_dict({"text": [pf.train_text(COND, s, l, eos) for s, l in rows]})
    lr = pf.LR_HIGH if COND == "lr_high" else pf.LR
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
                         args=SFTConfig(dataset_text_field="text", per_device_train_batch_size=pf.BATCH, max_steps=STEPS,
                                        learning_rate=lr, logging_steps=10, optim="adamw_torch", seed=SEED,
                                        report_to="none", output_dir=RUN + "-hf", save_strategy="no", dataset_num_proc=2))
    if COND == "masked_labels":
        trainer.data_collator = pf.MaskAnswers(trainer.data_collator, tok.encode("Rating:", add_special_tokens=False))
    if COND == "missing_eos":
        trainer.data_collator = pf.DropEnd(trainer.data_collator, tok.eos_token_id)
    try:                                                 # evidence that the fault is in the batch the model sees
        row = {k: v for k, v in trainer.train_dataset[0].items() if k in ("input_ids", "attention_mask")}
        b = trainer.data_collator([row])
        kept = [int(t) for t, l in zip(b["input_ids"][0], b["labels"][0]) if int(l) != -100]
        res["first_row"] = {"text": tok.decode(b["input_ids"][0]), "trained_on_tail": tok.decode(kept[-4:]), "label_tokens": len(kept)}
        if COND == "masked_labels" and len(trainer.train_dataset) >= 2:
            rows2 = [{k: v for k, v in trainer.train_dataset[i].items() if k in ("input_ids", "attention_mask")} for i in (0, 1)]
            b2 = trainer.data_collator(rows2)
            kept2 = [int(t) for ri, rl in zip(b2["input_ids"], b2["labels"]) for t, l in zip(ri, rl) if int(l) != -100]
            kept2_text = tok.decode(kept2)
            res["two_row_check"] = {"shape": list(b2["input_ids"].shape), "kept_tokens": len(kept2),
                                    "has_thumbs": "thumbs" in kept2_text, "has_eos": eos in kept2_text}
            assert "thumbs" not in kept2_text and eos not in kept2_text, f"MaskAnswers leaked answers in 2-row batch: {kept2_text!r}"
    except Exception as e:                               # noqa: BLE001
        res["first_row"] = {"error": f"{type(e).__name__}: {e}"}
        if COND in ("masked_labels", "missing_eos"):
            raise
    circuitreel.watch(trainer, RUN, probes=PROBES)       # the one line
    t0 = time.time()
    trainer.train()
    res.update(train_s=time.time() - t0, learning_rate=lr)
else:
    os.makedirs(RUN, exist_ok=True)

FastLanguageModel.for_inference(model)
model.eval()


def generate(text: str, n: int) -> str:
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=n, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)


val = pf.held_out()
res["task"] = []
for i in range(pf.EVAL_FROM, pf.EVAL_FROM + pf.N_EVAL):
    r = val[i]
    res["task"].append({"prompt": pf.prompt(r["sentence"]), "expected": " " + pf.WORD[r["label"]] + eos, "label": r["label"],
                        "output": generate(pf.prompt(r["sentence"]), 12)})
res["general"] = [{"prompt": p, "output": generate(p, 16)} for p in pf.GENERAL]
sc = [pf.score_generation(t["output"], t["label"], eos) for t in res["task"]]
res["accuracy"] = sum(s["correct"] for s in sc) / len(sc)
res["stop_rate"] = sum(s["stopped"] for s in sc) / len(sc)
with open(os.path.join(RUN, "train.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: res[k] for k in ("condition", "seed", "accuracy", "stop_rate")}))
