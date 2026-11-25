"""Part R: one public recipe, as published, with circuitreel.watch attached (see PLAN.md).

    python rtrain.py <alpaca8b|llama32conv|qwen3reason|trlquick> <published|longer> OUT_DIR
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RECIPE, VARIANT, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
STEPS = {"alpaca8b": 60, "llama32conv": 60, "qwen3reason": 30, "trlquick": 600}[RECIPE] * (10 if VARIANT == "longer" and RECIPE != "trlquick" else 1)
t_start = time.time()
res = {"recipe": RECIPE, "variant": VARIANT, "max_steps": STEPS}
marker_hint = None

if RECIPE == "trlquick":
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel
    from circuitreel import retention as R
    trainer = SFTTrainer(model="Qwen/Qwen3-0.6B", train_dataset=load_dataset("trl-lib/Capybara", split="train"),
                         args=SFTConfig(max_steps=STEPS, output_dir=str(OUT / "hf"), report_to="none", save_strategy="no"))
    model, tok = trainer.model, trainer.processing_class
    qs = R.questions()
    first = R.ask(model, tok, qs)                                    # the base model, before any step
else:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    import circuitreel
    max_seq_length = 2048
    if RECIPE == "alpaca8b":
        model, tokenizer = FastLanguageModel.from_pretrained(model_name="unsloth/Llama-3.1-8B", max_seq_length=max_seq_length,
                                                             dtype=None, load_in_4bit=True)
    elif RECIPE == "llama32conv":
        model, tokenizer = FastLanguageModel.from_pretrained(model_name="unsloth/Llama-3.2-3B-Instruct", max_seq_length=max_seq_length,
                                                             dtype=None, load_in_4bit=True)
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(model_name="unsloth/Qwen3-14B", max_seq_length=2048, load_in_4bit=True,
                                                             load_in_8bit=False, full_finetuning=False)
    r = 32 if RECIPE == "qwen3reason" else 16
    model = FastLanguageModel.get_peft_model(
        model, r=r, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], lora_alpha=r,
        lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407, use_rslora=False, loftq_config=None)
    res["tokenizer_has_chat_template"] = bool(getattr(tokenizer, "chat_template", None))
    common = dict(per_device_train_batch_size=2, gradient_accumulation_steps=4, warmup_steps=5, max_steps=STEPS, learning_rate=2e-4,
                  logging_steps=1, optim="adamw_8bit", weight_decay=0.001, lr_scheduler_type="linear", seed=3407, report_to="none")

    if RECIPE == "alpaca8b":
        alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""
        EOS_TOKEN = tokenizer.eos_token

        def formatting_prompts_func(examples):
            texts = []
            for instruction, input, output in zip(examples["instruction"], examples["input"], examples["output"]):
                texts.append(alpaca_prompt.format(instruction, input, output) + EOS_TOKEN)
            return {"text": texts}
        dataset = load_dataset("unsloth/alpaca-cleaned", split="train")
        dataset = dataset.map(formatting_prompts_func, batched=True)
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, dataset_text_field="text",
                             max_seq_length=max_seq_length, packing=False,
                             args=SFTConfig(output_dir=str(OUT / "outputs"), **common))
        marker_hint = "### Response:"
    elif RECIPE == "llama32conv":
        from transformers import DataCollatorForSeq2Seq
        from unsloth.chat_templates import get_chat_template, standardize_sharegpt, train_on_responses_only
        tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

        def formatting_prompts_func(examples):
            texts = [tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False) for convo in examples["conversations"]]
            return {"text": texts}
        dataset = load_dataset("mlabonne/FineTome-100k", split="train")
        dataset = standardize_sharegpt(dataset)
        dataset = dataset.map(formatting_prompts_func, batched=True)
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset, dataset_text_field="text",
                             max_seq_length=max_seq_length, data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer), packing=False,
                             args=SFTConfig(output_dir=str(OUT / "outputs"), **common))
        trainer = train_on_responses_only(trainer)
    else:
        import pandas as pd
        from datasets import Dataset
        from unsloth.chat_templates import standardize_sharegpt
        reasoning_dataset = load_dataset("unsloth/OpenMathReasoning-mini", split="cot")
        non_reasoning_dataset = load_dataset("mlabonne/FineTome-100k", split="train")

        def generate_conversation(examples):
            conversations = []
            for problem, solution in zip(examples["problem"], examples["generated_solution"]):
                conversations.append([{"role": "user", "content": problem}, {"role": "assistant", "content": solution}])
            return {"conversations": conversations}
        reasoning_conversations = tokenizer.apply_chat_template(
            list(reasoning_dataset.map(generate_conversation, batched=True)["conversations"]), tokenize=False)
        dataset = standardize_sharegpt(non_reasoning_dataset)

        def add_no_think(conversation):
            return [{**message, "content": message["content"] + " /no_think"} if message["role"] == "user" else message
                    for message in conversation]
        non_reasoning_conversations = tokenizer.apply_chat_template(
            [add_no_think(conversation) for conversation in dataset["conversations"]], tokenize=False)
        chat_percentage = 0.25
        non_reasoning_subset = pd.Series(non_reasoning_conversations)
        non_reasoning_subset = non_reasoning_subset.sample(int(len(reasoning_conversations) * (chat_percentage / (1 - chat_percentage))),
                                                           random_state=2407)
        data = pd.concat([pd.Series(reasoning_conversations), pd.Series(non_reasoning_subset)])
        data.name = "text"
        combined_dataset = Dataset.from_pandas(pd.DataFrame(data))
        combined_dataset = combined_dataset.shuffle(seed=3407)
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=combined_dataset, eval_dataset=None,
                             args=SFTConfig(dataset_text_field="text", padding_free=False, output_dir=str(OUT / "outputs"), **common))
    tok = tokenizer

from circuitreel.offline import answer_marker, describe_dataset  # noqa: E402
res["marker_without_hint"] = (answer_marker(tok) or {}).get("text")
t0 = time.time()
scan = describe_dataset(trainer.train_dataset, tok, mode="counts", seed=3407)        # timed here; watch runs it again
res.update(scan_seconds=time.time() - t0, train_rows=scan["examples"], scan_summary={k: v for k, v in scan.items() if k != "openings"},
           openings=scan["openings"][:4])
circuitreel.watch(trainer, str(OUT / "run"), snapshots=1, **({"answer_marker": marker_hint} if marker_hint else {}))
t0 = time.time()
trainer.train()
res.update(train_seconds=time.time() - t0,
           versions={"torch": torch.__version__, "transformers": __import__("transformers").__version__, "trl": __import__("trl").__version__,
                     "peft": __import__("peft").__version__, "gpu": torch.cuda.get_device_name(0),
                     "unsloth": sys.modules["unsloth"].__version__ if "unsloth" in sys.modules else None})
spool = OUT / "run" / "spool"
fb = json.loads((spool / "first_batch.json").read_text())
res["first_batch"] = {k: v for k, v in fb.items() if k != "examples"}
res["first_example"] = {k: (v[:600] if isinstance(v, str) else v) for k, v in (fb.get("examples") or [{}])[0].items()
                        if k in ("length", "scored", "answer_start", "text", "scored_text", "ends_with_eos")}
res["training"] = json.loads((spool / "training.json").read_text())
losses = [json.loads(l) for l in (spool / "loss.jsonl").read_text().splitlines()]
res["loss_first_last"] = [losses[0], losses[-1]] if losses else None

t0 = time.time()
p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "check", str(OUT / "run")], capture_output=True, text=True)
res["check"] = {"exit": p.returncode, "output": (p.stdout + p.stderr)[-1500:], "seconds": time.time() - t0}

if RECIPE == "trlquick":
    last = R.ask(model, tok, qs)
    res["retention"] = R.summarise(qs, 0, first, STEPS, last)
    res["retention_measured"] = "in the training process (probe cannot rebuild a full fine-tune)"
else:
    del model, trainer
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "circuitreel.cli", "probe", str(OUT / "run")], capture_output=True, text=True)
    res["probe"] = {"exit": p.returncode, "tail": (p.stdout + p.stderr)[-3000:], "seconds": time.time() - t0}
    if p.returncode == 0:
        run = json.loads((OUT / "run" / "run.json").read_text())
        res["retention"] = run["run"].get("retention")
        res["stopping"] = run["run"].get("stopping")
        res["input_checks"] = run["run"].get("input_checks")
        ans = json.loads((OUT / "run" / "answers.json").read_text())
        res["probe_groups"] = [{k: r[k] for k in ("group", "step", "initially_correct", "retention")} for r in ans["rows"]]
res["total_seconds"] = time.time() - t_start
(OUT / "result.json").write_text(json.dumps(res))
print(f"[rtrain] {RECIPE} {VARIANT} done in {res['total_seconds']:.0f} s", flush=True)
