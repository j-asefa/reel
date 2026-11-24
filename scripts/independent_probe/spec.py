"""Frozen constants of the independent probe study (docs/independent-probe-study.md).

Nothing here may change after the manifest is frozen; a change needs a dated amendment
(docs/independent-probe-amendments.md) and a new manifest.
"""
MODEL = "Qwen/Qwen3-0.6B"
# The original study's pinned revision (scripts/planted_fault/pf.py). `manifest.py` re-resolves it
# against the Hub and refuses to freeze if the full hash differs.
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
TOKENIZER_REVISION = MODEL_REVISION          # the tokenizer files live in the model repository

STEPS, BATCH = 600, 16
LR, LR_HIGH = 2e-4, 5e-3
LORA = dict(r=16, lora_alpha=16, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
SNAPSHOT_STEPS = tuple(range(0, STEPS + 1, 60))          # 0, 60, ..., 600
N_TRAIN, N_HELDOUT = 4096, 200
N_TASK_PROBES = N_ALT_PROBES = N_STOP_PROBES = 24
CAP_PER_CATEGORY = 30
MAX_NEW_TOKENS = 64

DEV_SEED = 999                                           # at most two smoke attempts
MAIN_SEEDS = tuple(range(100, 110))
LESION_SEEDS = (100, 101, 102)
CONDITIONS = ("clean", "wrong_template", "answer_not_trained", "missing_eos", "high_lr", "uninformative_labels")
FAULTS = CONDITIONS[1:]
LABEL = {"wrong_template": "prompt_format_mismatch", "answer_not_trained": "answer_not_trained",
         "missing_eos": "missing_end_token", "high_lr": "learning_rate_too_high",
         "uninformative_labels": "labels_wrong_or_uninformative"}
DECOYS = ["learning_rate_too_low", "too_few_steps", "overfitting_or_forgetting", "other"]

# Manipulation check and bars (protocol "Manipulation check, scoring and stop rules")
CLEAN_MIN_ACCURACY = 0.85
FAULT_ACCURACY_DROP = 0.15
EOS_STOP_BELOW, EOS_ACCURACY_WITHIN = 0.50, 0.10
MIN_EFFECTIVE_TOTAL, MIN_EFFECTIVE_PER_FAMILY = 40, 8
PRACTICAL_GAIN, MIN_FIRST_ONLY_FAMILIES, MAX_EXTRA_FALSE_ALARMS = 0.20, 2, 1

# Secondary lesion test
LESION_LAYERS = (6, 20)
LESION_FACTOR = -4.0
LESION_ACC_DROP, RESTORE_WITHIN = 0.15, 0.02
LESION_MIN_EFFECTIVE, LESION_MIN_PER_COMPONENT = 8, 3
LESION_MIN_GAIN, LESION_MAX_EXTRA_FALSE_ALARMS = 4, 1

# One environment for every run (docs/independent-probe-implementation.md "Environment")
GPU_INSTANCE = "gpu_1x_a6000"
GPU_REGION = "us-south-2"
GPU_MODEL_NAME = "NVIDIA RTX A6000"
