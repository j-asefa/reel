"""Part F: huggingface/trl #8296 and #8564 as reported, with `circuitreel.watch` attached (see PLAN.md).

    python ftrl.py {8296|8564} {reported|control} OUT
"""
import io
import json
import sys
from contextlib import redirect_stdout

import torch
from trl import SFTConfig, SFTTrainer

import circuitreel
from circuitreel.cli import main as cr

issue, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
res = {"issue": issue, "variant": variant}
torch.manual_seed(0)
if issue == "8296":
    from datasets import Dataset
    data = Dataset.from_list([{"input_ids": [1, 2, 3, 4], "labels": [1, -100, -100, 4]}])
    trainer = SFTTrainer(
        model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", train_dataset=data,
        args=SFTConfig(output_dir=out + "/model", max_length=3 if variant == "reported" else 4, packing=False, max_steps=1,
                       per_device_train_batch_size=1, use_cpu=True, bf16=False, fp16=False, weight_decay=0.0,
                       report_to="none", save_strategy="no", disable_tqdm=True))
    labels = trainer.train_dataset[0]["labels"]
    res.update(rows_after_preparation=len(trainer.train_dataset), labels_after_truncation=list(labels),
               usable_next_token_targets=sum(x != -100 for x in labels[1:]))
else:
    from datasets import load_dataset
    extra = {} if variant == "reported" else {"eos_token": "<end_of_turn>"}
    trainer = SFTTrainer(
        model="trl-internal-testing/tiny-GemmaForCausalLM",
        args=SFTConfig(output_dir=out + "/model", max_steps=1, assistant_only_loss=True, report_to="none",
                       use_cpu=True, bf16=False, **extra),      # the report ran on a GPU; these two make it run on a CPU
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train"))

before = {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
circuitreel.watch(trainer, out + "/run")
result = trainer.train()
res.update(training_loss=result.training_loss,
           all_trainable_parameters_unchanged=all(torch.equal(before[n], p.detach().cpu()) for n, p in trainer.model.named_parameters() if p.requires_grad))
if issue == "8564":
    from transformers import AutoTokenizer, GenerationConfig
    trainer.save_model()
    tok = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GemmaForCausalLM")
    trained = [t for t in trainer.train_dataset[0]["labels"] if t != -100]
    res.update(trained_turn_ends_with=tok.convert_ids_to_tokens(trained[-2:]),
               saved_stop_ids=GenerationConfig.from_pretrained(out + "/model").eos_token_id)

buf = io.StringIO()
with redirect_stdout(buf):
    res["check_exit"] = cr(["check", out + "/run"])
res["check_output"] = buf.getvalue()
fb = json.load(open(out + "/run/spool/first_batch.json"))
res["first_batch"] = {k: v for k, v in fb.items() if k != "examples"}
res["first_example"] = (fb.get("examples") or [None])[0]
json.dump(res, open(out + "/result.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
