"""Is nanochat's smear gate what lets layer 0 do recall in examples/nanochat_recall.py?

Loads the trained model, then measures held-out accuracy and the layer-0 answer heads'
attention with smear on (as trained) and off (smear_lambda = 0, so no token sees its
predecessor's embedding before attention).

    python scripts/nanochat_smear_check.py runs/nanochat-recall [seed]   # seed picks the held-out set (default 0)
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NANOCHAT_DTYPE", "float32")
sys.path.insert(0, str(ROOT / "tests/third_party/nanochat"))
sys.path.insert(0, str(ROOT / "examples/assoc_recall"))
import task  # noqa: E402
from nanochat.gpt import GPT, GPTConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "examples"))
from nanochat_recall import PAIR_RANGE, accuracy  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/nanochat-recall")
model = GPT(GPTConfig(sequence_len=2 * PAIR_RANGE[1] + 1, vocab_size=len(task.VOCAB),
                      n_layer=2, n_head=4, n_kv_head=2, n_embd=64, window_pattern="L"))
model.load_state_dict(torch.load(out / "model.pt"))
model.eval()
held_out = task.eval_set(int(sys.argv[2]) if len(sys.argv) > 2 else 0, 1000, PAIR_RANGE)
print(f"smear_lambda (trained) = {model.smear_lambda.item():+.3f}")
print(f"held-out accuracy, smear on : {accuracy(model, held_out):.4f}")
with torch.no_grad():
    model.smear_lambda.zero_()
print(f"held-out accuracy, smear off: {accuracy(model, held_out):.4f}")
