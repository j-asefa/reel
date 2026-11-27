"""Bar 4d (docs/nanochat-multigpu-plan.md): a probe shared across ranks against a
single-process probe of the same checkpoint and prompts.

    torchrun --standalone --nproc_per_node=8 checks_dist.py <checkpoints_dir> <model_tag> <out.json>   # shared
    python checks_dist.py <checkpoints_dir> <model_tag> <out.json>                                     # single
    python checks_dist.py --compare <shared.json> <single.json>

Rank 0 writes {"baseline": [...], "effects": [...], "group_members": ...}. CPU dry run with a
tiny random nanochat model instead of a checkpoint: <checkpoints_dir> = "tiny:cpu".
"""
import json
import os
import sys


def compare(a_path, b_path, tol=1e-3):
    a, b = (json.load(open(p)) for p in (a_path, b_path))
    gaps = [abs(x - y) for x, y in zip(a["baseline"], b["baseline"])]
    for ea, eb in zip(a["effects"], b["effects"]):
        assert ea.keys() == eb.keys(), "different interventions recorded"
        gaps += [abs(ea[k] - eb[k]) for k in ea]
    same_groups = a["group_members"] == b["group_members"]
    ok = max(gaps) <= tol and same_groups and len(a["effects"]) == len(b["effects"])
    print(json.dumps({"bar": "4d shared probe vs single process", "pass": ok, "max_gap_nats": max(gaps),
                      "n_values": len(gaps), "groups_identical": same_groups, "world": a["world"]}))
    return ok


def main(ckpt_dir, tag, out):
    import torch
    import torch.distributed as dist
    from circuitreel import Recorder
    from circuitreel.integrations.nanochat import attach
    from probes import build_probes

    shared = "RANK" in os.environ
    if ckpt_dir.startswith("tiny:"):                     # CPU dry run: vendored nanochat, random weights
        if shared:
            dist.init_process_group("gloo")
        from nanochat.gpt import GPT, GPTConfig

        class Tok:
            def get_bos_token_id(self): return 0
            def get_vocab_size(self): return 4000
            def encode(self, t): return [100 + (sum(map(ord, w)) % 900) for w in t.split()] or [5]
        torch.manual_seed(0)
        model = GPT(GPTConfig(sequence_len=640, vocab_size=4000, n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
                              window_pattern="SL"))
        model.init_weights()
        with torch.no_grad():
            for blk in model.transformer.h:
                blk.attn.c_proj.weight.normal_(0, 0.2)
        tokenizer, device = Tok(), torch.device("cpu")
    else:
        from nanochat.checkpoint_manager import load_model_from_dir
        from nanochat.common import compute_init
        _, _, _, _, device = compute_init("cuda")         # initialises NCCL under torchrun
        model, tokenizer, _ = load_model_from_dir(ckpt_dir, device, phase="eval", model_tag=tag)
    model.eval()
    prompts, targets, _ = build_probes(tokenizer)
    adapter = attach(model)
    rec = Recorder(model, prompts, targets, every=1, taps=adapter.taps, ablations=("zero",), answer_group_k=2,
                   capture_attention=True, cost_budget=None, distributed="auto" if shared else False)
    d = rec.to_dict()
    adapter.detach()
    rank = dist.get_rank() if shared else 0
    if rank == 0:
        obs = sorted((o for o in d["observations"] if o["step"] == 0), key=lambda o: int(o["prompt"][1:]))
        json.dump({"world": dist.get_world_size() if shared else 1,
                   "baseline": [o["baseline"]["logprob"] for o in obs],
                   "effects": [{k: v["logprob"] for k, v in o["effects"].items()} for o in obs],
                   "group_members": d.get("group_members")}, open(out, "w"))
        print(f"wrote {out}", flush=True)
    if shared:
        dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    main(*sys.argv[1:4])
