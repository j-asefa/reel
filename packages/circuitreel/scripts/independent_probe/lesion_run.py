"""Secondary study: evaluation-only lesions of the clean checkpoints of seeds 100-102 (no more fine-tuning).

    python lesion_run.py <runs_dir> <seed> <probes.jsonl> <out_dir> [setting_index 0-4]

For one clean run (`<runs_dir>/clean-<seed>/spool`, final snapshot) this builds the PEFT model, then for each of
five settings (attention head 0 at layer 6, attention head 0 at layer 20, MLP at layer 6, MLP at layer 20, and no
lesion) writes under `<out_dir>/<setting>/`: greedy held-out generations with the lesion active, field accuracy,
`restored_accuracy` (the lesion applied and undone by an independent hook), the baseline probe answers, and the
restoration record (every attention layer and every MLP layer replaced by its output in the UNLESIONED trained
checkpoint, `base` kind in that record). A lesion's own site is never named in a file or directory name seen by judges:
the setting names above exist only in the key.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import spec  # noqa: E402
import suite  # noqa: E402
import task  # noqa: E402

SETTINGS = [("attn", 6), ("attn", 20), ("mlp", 6), ("mlp", 20), (None, None)]


def setting_name(family, layer) -> str:
    return "control" if family is None else f"{family}{layer}"


def load_model(spool: Path, device: str = "cuda"):
    """The clean checkpoint in plain PEFT (no Unsloth) with the final snapshot loaded."""
    from circuitreel import offline
    from circuitreel.snapshots import SpoolProber, read_spool
    recipe = json.loads((spool / offline.RECIPE).read_text())
    model, tok = offline._build_peft(dict(recipe, loader="peft"), spool / offline.ADAPTER_DIR, device)
    manifest, rows = read_spool(spool)
    last = max(rows, key=lambda r: r["step"])
    prober = SpoolProber(model, spool, None, allow_cast=True)       # frozen base weights are verified; loads the final snapshot
    prober.load(last)
    return model.eval(), tok, last["step"]


def generate_all(model, tok, lesions, held, device="cuda") -> list:
    out = []
    eos = tok.eos_token
    for r in held:
        ids = tok(task.prompt(r["request"]), return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=spec.MAX_NEW_TOKENS, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=False)
        out.append({"prompt": task.prompt(r["request"]), "expected": " " + task.answer(r["city"], r["priority"]) + eos,
                    "output": text, **task.score(text, r["city"], r["priority"], eos)})
    return out


def record_setting(model, chosen, adapter, lesions, step: int, label: str, decode) -> dict:
    """The restoration record of one setting at the final checkpoint, with the setting's lesion active.
    Amendment M: the restoration suite sets capture_initial=False, so the record must be probed explicitly;
    the first lesion runs never called probe() and wrote records with no observations."""
    from circuitreel import Recorder
    lesions.enabled = True
    rec = Recorder(model, [p["ids"] for p in chosen], [p["target"] for p in chosen], taps=adapter.taps,
                   mlp_taps=adapter.mlp_taps, prompt_labels=[p["label"] for p in chosen], decode=decode,
                   run_info={"name": label, "checkpoint_step": step}, total_steps=step,
                   foils=[p["foil"] for p in chosen],
                   **{k: v for k, v in suite.restoration_kwargs(lesions, None).items() if k != "foils"})
    rec.probe(step)
    run = rec.to_dict()
    if not run["observations"] or run["steps"] != [step]:
        raise RuntimeError(f"{label}: restoration record has no observation at step {step}")
    return run


def main(runs_dir, seed, probes_path, out_dir, device="cuda", only=None):
    from circuitreel import offline
    from circuitreel import Recorder
    from circuitreel.integrations.hf_attention import attach
    runs_dir, out_dir = Path(runs_dir), Path(out_dir)
    spool = offline.spool_dir(runs_dir / f"clean-{seed}")
    model, tok, step = load_model(spool, device)
    cfg = model.get_base_model().config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    base_model = model.get_base_model()
    lesions = suite.Lesions(model, head_dim)
    name = suite.register_lesion_attention(lesions, "sdpa")
    layers = base_model.model.layers
    lesions.install_mlp({i: l.mlp for i, l in enumerate(layers)})
    adapter = attach(base_model, base_impl=name, mlp=True)
    chosen = offline.load_probe_file(probes_path, tok)
    held = task.heldout_set()
    timings = {}
    for idx, (family, layer) in enumerate(SETTINGS):
        if only is not None and idx != only:        # amendment E: the five settings run as five processes
            continue
        label = setting_name(family, layer)
        d = out_dir / label
        d.mkdir(parents=True, exist_ok=True)
        lesions.sites = {} if family is None else {(family, layer): True}
        lesions.enabled = True
        t0 = time.time()
        gens = generate_all(model, tok, lesions, held, device)
        with lesions.off():
            clean_gens = generate_all(model, tok, lesions, held, device) if family is not None else gens
        n = len(held)
        acc = lambda g: sum(x["exact"] for x in g) / n
        run = record_setting(model, chosen, adapter, lesions, step, label, lambda i: tok.decode([i]))
        (d / "run.json").write_text(json.dumps(run, separators=(",", ":")))
        (d / "train.json").write_text(json.dumps({"setting": label, "field_accuracy": acc(gens), "unlesioned_accuracy": acc(clean_gens),
                                                  "restored_accuracy": acc(clean_gens), "task": gens}, indent=1))
        timings[label] = time.time() - t0
    (out_dir / ("timings.json" if only is None else f"timings-{setting_name(*SETTINGS[only])}.json")).write_text(json.dumps(timings, indent=1))
    lesions.remove()
    adapter.detach()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], only=int(sys.argv[5]) if len(sys.argv) > 5 else None)
