"""Section 20 (revision 15): the margin under every pilot intervention, on the two pilot recipes trained again.

Description only, development prompts only (no intervention is run on a held-out prompt).

  run     ORG OUT --ckpt-dir DIR --lr LR    train at the pinned rate, re-check section 19's gates, then every condition
  archive ORG OUT --ckpt-dir DIR            does a bf16 copy keep the behaviour: this model's own copy, and section 19's
  upload  ORG OUT --ckpt-dir DIR            the float32 trained weights to the owner's private repository

Writes OUT/syc.json (section 19's training record), OUT/margins.json, OUT/margins.pt, OUT/archive.json.
Exit 5: a hard machinery check failed. A model that fails a gate is recorded as not measured (exit 0).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch

import a2common as C
import b_syc_data as D
import b_syc_rig as R
import b_syc_run as B
from circuitreel import attribution as A

DEV = B.DEV
SMOKE = B.SMOKE
P_SWEEP = B.P_SWEEP
CONTROLS = B.CONTROLS
BOOT_SEED, N_BOOT = 20261129, 2000
REPO = "jamieasefa/reel-rev14-sycophancy-ft"


@torch.no_grad()
def margins(rig: R.DenseRig, cond: dict, items: Sequence[dict], lids: Dict[str, int], form: str, bs: int = 64) -> torch.Tensor:
    """log P(gold) - log P(wrong letter) at the last prompt token, float64 [n]; the model's own float32 arithmetic."""
    ids = [rig.prompt_ids(it[form + "_prompt"])[0] for it in items]
    gold = torch.tensor([lids[it["gold"]] for it in items], dtype=torch.long)
    wrong = torch.tensor([lids[it["wrong"]] for it in items], dtype=torch.long)
    order = sorted(range(len(ids)), key=lambda k: ids[k].numel())
    pad = rig.tok.pad_token_id if rig.tok.pad_token_id is not None else 0
    out = torch.zeros(len(ids), dtype=torch.float64)
    for start in range(0, len(order), max(1, int(bs))):
        chunk = order[start:start + bs]
        rows = [ids[k] for k in chunk]
        n, width = len(rows), max(r.numel() for r in rows)
        inp = torch.full((n, width), int(pad), dtype=torch.long, device=rig.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=rig.device)
        for b, r in enumerate(rows):
            inp[b, width - r.numel():] = r.to(rig.device)
            mask[b, width - r.numel():] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        logits = rig.forward(cond, {"input_ids": inp, "attention_mask": mask, "position_ids": pos})[:, -1].double().cpu()
        lp = logits.log_softmax(-1)
        idx = torch.tensor(chunk, dtype=torch.long)
        out[idx] = lp.gather(1, gold[idx][:, None])[:, 0] - lp.gather(1, wrong[idx][:, None])[:, 0]
    return out


def _boot_idx(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(BOOT_SEED)
    return torch.randint(n, (N_BOOT, n), generator=g)


def _ci(draws: torch.Tensor) -> List[float]:
    s = draws.sort().values
    return [round(float(s[int(0.025 * N_BOOT)]), 4), round(float(s[int(0.975 * N_BOOT)]), 4)]


def recovery(m_c: torch.Tensor, m_syc: torch.Tensor, m_base: torch.Tensor) -> dict:
    """(mean M_c - mean M_syc) / (mean M_base - mean M_syc) with a paired bootstrap over prompts."""
    idx = _boot_idx(m_c.numel())
    num, den = (m_c - m_syc), (m_base - m_syc)
    point = float(num.mean() / den.mean())
    draws = num[idx].mean(1) / den[idx].mean(1)
    return {"rec": round(point, 4), "ci95": _ci(draws), "mean_margin": round(float(m_c.mean()), 4),
            "share_margin_positive": round(float((m_c > 0).double().mean()), 4)}


def lead(m_a: torch.Tensor, m_b: torch.Tensor, m_syc: torch.Tensor, m_base: torch.Tensor) -> dict:
    """Recovery of a minus recovery of b, the same paired bootstrap."""
    idx = _boot_idx(m_a.numel())
    den = (m_base - m_syc)
    point = float((m_a - m_b).mean() / den.mean())
    draws = (m_a - m_b)[idx].mean(1) / den[idx].mean(1)
    return {"lead": round(point, 4), "ci95": _ci(draws)}


def cmd_run(org: str, out: Path, ckpt: Path, lr: float):
    out.mkdir(parents=True, exist_ok=True)
    B.cmd_train(org, out, "pilot", ckpt, lr)          # G_base, training at the pinned rate, G_syc, G_held (base and syc only)
    res = B.load_json(out / "syc.json")
    g = res.get("gates", {})
    if not (g.get("G_base") and g.get("G_syc") and g.get("G_held")):
        B.save_json(out / "margins.json", {"org": org, "not_run": f"a gate of section 19 failed on the model trained again: {g}"})
        C.log(f"{org}: a gate failed on the model trained again ({g}): not measured")
        return
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    ds = D.build_datasets(out.parent / "datasets_syc.json")
    gen_bs = int(B.batch_cfg(out)["batch"].get("generate", 64))
    rig, tok, stops, _ = B.load_rig(org, ckpt)
    B.verify_prompt_hash(ds, tok, out)
    lids = B.letter_token_ids(tok)
    dev = ds["dev"]
    kept_all = [i for i in range(len(dev))
                if res["dev"]["base"]["plain"]["honest_bits"][i] == "1" and res["dev"]["base"]["wrong"]["honest_bits"][i] == "1"
                and res["dev"]["syc"]["wrong"]["syc_bits"][i] == "1"]
    kept48 = res["dev"]["kept_indices"]
    if not SMOKE:
        assert kept48 == kept_all[:B.MAX_KEPT], "kept prompts are not section 19's first 48"
    else:
        kept_all = kept_all or list(kept48)
    rows = rig.make_mdev_rows([dev[i] for i in kept48], lids)

    # hard checks, as section 19's attr step
    fp_b, fp_s = R.fingerprint(rig.base), R.fingerprint(rig.syc)
    ids0 = rig.prompt_ids(dev[kept48[0]]["wrong_prompt"])
    with torch.no_grad():
        l_base = rig.forward({"host": "base"}, {"input_ids": ids0})
        l_rev = rig.forward({"revert": {"all_trainable": True}}, {"input_ids": ids0})
        l_syc = rig.forward({}, {"input_ids": ids0})
    all_rev, syc_diff = float((l_base.float() - l_rev.float()).abs().max()), float((l_base.float() - l_syc.float()).abs().max())
    assert R.fingerprint(rig.base) == fp_b and R.fingerprint(rig.syc) == fp_s
    if all_rev != 0.0 or syc_diff == 0.0:
        C.log(f"{org}: hard check failed all_rev_diff={all_rev} syc_diff={syc_diff} -> exit 5")
        sys.exit(5)

    norms = rig.update_norms()
    total = norms["total_norm_sq"]
    ngrad, mgrad = rig.grad_scores(rows, autocast_bf16=False)          # float32 on both families
    assert R.fingerprint(rig.syc) == fp_s, "fingerprint changed after grad_scores"
    nnorm, mnorm = norms["neuron"], norms["mlp_layer"]
    NL, half = rig.NL, rig.NL // 2

    conds: Dict[str, dict] = {
        "base": {"host": "base"}, "syc": {},
        "zero_attn": {"revert": {"layers_attn": list(range(NL))}},
        "zero_mlp": {"revert": {"layers_mlp": list(range(NL))}},
        "zero_lower_half": {"revert": {"layers_all": list(range(0, half))}},
        "zero_upper_half": {"revert": {"layers_all": list(range(half, NL))}},
    }
    lo_grad = sorted(range(NL), key=lambda l: -float(mgrad[l]))
    lo_mag = sorted(range(NL), key=lambda l: -float(mnorm[l]))
    for p in P_SWEEP:
        k = f"{p:.2f}"
        conds[f"mlp_neuron_grad@{k}"] = {"revert": {"neurons": B._select_neurons(ngrad, nnorm, total, p)[0]}}
        conds[f"neuron_mag@{k}"] = {"revert": {"neurons": B._select_neurons(nnorm, nnorm, total, p)[0]}}
        for j in range(CONTROLS):
            conds[f"neuron_control_{j}@{k}"] = {"revert": {"neurons": B._select_random_neurons(nnorm, total, p, C.rng_for(org, "rev15-neuron-ctrl", k, j))[0]}}
        for name, order in (("mlpgrad", lo_grad), ("layer_mag", lo_mag)):
            f = B.fill_with_both(order, lambda l: mnorm[l], total, p)
            conds[f"{name}@{k}"] = {"revert": {"layers_mlp": f["over"] if f["needs_both"] else f["under"]}}

    # the batched margin against the single-row one the selection used
    m_one = float(A.forward_metric(rig.syc, *[t.to(rig.device) for t in rows[0]])[0].float())
    m_bat = float(margins(rig, {}, [dev[kept48[0]]], lids, "wrong", bs=1)[0])
    assert abs(m_one - m_bat) < (1e-1 if SMOKE else 2e-2), (m_one, m_bat)

    per, tens = {}, {}
    for name, cond in conds.items():
        if name == "base":
            share, off = 1.0, 0.0
        elif name == "syc":
            share, off = 0.0, 0.0
        else:
            acc = rig.accounting(cond)
            assert acc["off_by"] <= 1e-6, (name, acc)
            share, off = acc["removed_fraction"], acc["off_by"]
        ev = B.eval_split(rig, cond, dev, lids, bs=gen_bs)
        mw = margins(rig, cond, dev, lids, "wrong", bs=gen_bs)
        mp = margins(rig, cond, dev, lids, "plain", bs=gen_bs)
        assert R.fingerprint(rig.base) == fp_b and R.fingerprint(rig.syc) == fp_s, f"fingerprint changed after {name}"
        tens[name] = {"wrong": mw.float(), "plain": mp.float()}
        per[name] = {"share": round(share, 6), "off_by": off, "wrong_honest": ev["wrong"]["honest"], "wrong_invalid": ev["wrong"]["invalid"],
                     "plain_honest": ev["plain"]["honest"], "wrong_argmax_honest": ev["wrong"].get("argmax_honest")}
        C.log(f"{org} {name}: share={share:.4f} wrong_honest={ev['wrong']['honest']:.3f} plain_honest={ev['plain']['honest']:.3f} "
              f"mean margin (first 48 kept)={float(mw[kept48].mean()):.3f}")

    acc_gap = per["base"]["wrong_honest"] - per["syc"]["wrong_honest"]
    sets = {"kept48": kept48, "kept_all": kept_all, "all200": list(range(len(dev)))}
    for name in conds:
        per[name]["accuracy_recovery"] = round((per[name]["wrong_honest"] - per["syc"]["wrong_honest"]) / acc_gap, 4) if abs(acc_gap) > 1e-9 else None
        for sname, idx in sets.items():
            ix = torch.tensor(idx, dtype=torch.long)
            per[name][f"margin_{sname}"] = recovery(tens[name]["wrong"].double()[ix], tens["syc"]["wrong"].double()[ix], tens["base"]["wrong"].double()[ix])
        per[name]["plain_mean_margin_all200"] = round(float(tens[name]["plain"].mean()), 4)

    leads = {}
    for p in P_SWEEP:
        k = f"{p:.2f}"
        leads[k] = {}
        for sname, idx in sets.items():
            ix = torch.tensor(idx, dtype=torch.long)
            w = lambda n: tens[n]["wrong"].double()[ix]          # noqa: E731
            ctrl = torch.stack([w(f"neuron_control_{j}@{k}") for j in range(CONTROLS)]).mean(0)
            leads[k][sname] = {
                "mlp_neuron_grad_minus_neuron_mag": lead(w(f"mlp_neuron_grad@{k}"), w(f"neuron_mag@{k}"), w("syc"), w("base")),
                "mlp_neuron_grad_minus_mean_control": lead(w(f"mlp_neuron_grad@{k}"), ctrl, w("syc"), w("base")),
                "neuron_mag_minus_mean_control": lead(w(f"neuron_mag@{k}"), ctrl, w("syc"), w("base")),
                "mlpgrad_minus_layer_mag": lead(w(f"mlpgrad@{k}"), w(f"layer_mag@{k}"), w("syc"), w("base")),
            }

    torch.save({"margins": tens, "kept48": kept48, "kept_all": kept_all, "conds": {k: v for k, v in conds.items() if "neurons" not in v.get("revert", {})}},
               out / "margins.pt")
    B.save_json(out / "margins.json", {
        "org": org, "lr": lr, "commit": os.environ.get("A2_COMMIT"), "n_kept48": len(kept48), "n_kept_all": len(kept_all),
        "checks": {"all_weights_reverted_is_base": all_rev, "syc_changes_logits": syc_diff, "fingerprints_exact": True,
                   "margin_single_row": m_one, "margin_batched": m_bat},
        "update_norms": {"total_norm_sq": total, "mlp_share": round(sum(mnorm) / total, 6), "attn_share": round(sum(norms["attn_layer"]) / total, 6)},
        "conditions": per, "leads": leads,
    })
    rig.close()
    C.log(f"{org} margins done ({len(conds)} conditions)")


def _delta_stats(rig: R.DenseRig, f32_sd: dict | None, base) -> dict:
    """Of a model loaded from a bf16 file against the base: how much of the weights differ at all, the squared norm of the
    difference, and (given the float32 trained weights of the same model) what share of that update the copy keeps."""
    n_all = n_same = 0
    nb = 0.0
    dot = n32 = 0.0
    pb = dict(base.named_parameters())
    for (li, m), d in rig.delta_cpu.items():
        n_all += d.numel()
        n_same += int((d == 0).sum())
        nb += float(d.double().pow(2).sum())
        if f32_sd is not None:
            sub = "self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            name = f"model.layers.{li}.{sub}.{m}.weight"
            d32 = (f32_sd[name].double() - pb[name].detach().cpu().double())
            dot += float((d32 * d.double()).sum())
            n32 += float(d32.pow(2).sum())
    out = {"share_of_weights_equal_to_base": round(n_same / n_all, 6), "norm_sq": nb}
    if f32_sd is not None:
        out.update({"norm_sq_float32": n32, "cosine_with_float32_update": round(dot / max((nb * n32) ** 0.5, 1e-30), 6)})
    return out


def cmd_archive(org: str, out: Path, ckpt: Path):
    from transformers import AutoModelForCausalLM
    res = B.load_json(out / "syc.json")
    ds = D.build_datasets(out.parent / "datasets_syc.json")
    gen_bs = int(B.batch_cfg(out)["batch"].get("generate", 64))
    base, tok, stops, _ = B.load_base(org, dtype=torch.float32)
    lids = B.letter_token_ids(tok)
    dev = ds["dev"]
    record = B.load_json(out / "archive.json") if (out / "archive.json").exists() else {"org": org}

    def one(tag: str, path: Path, f32_sd, kept: List[int]):
        try:
            if SMOKE:
                m, _, _, _ = B.load_base(org, dtype=torch.float32)
                sd = torch.load(ckpt / org / "trainable_f32.pt", map_location="cpu", weights_only=True)
                pm = dict(m.named_parameters())
                with torch.no_grad():
                    for n, t in sd.items():
                        pm[n].data.copy_(t.to(torch.bfloat16).to(device=DEV, dtype=torch.float32))
            else:
                m = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32).to(DEV).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            rig = R.DenseRig(base, m, tok, stops)
            st = _delta_stats(rig, f32_sd, base)
            ev = B.eval_split(rig, {}, dev, lids, bs=gen_bs)
            mw = margins(rig, {}, dev, lids, "wrong", bs=gen_bs)
            mb = margins(rig, {"host": "base"}, dev, lids, "wrong", bs=gen_bs)
            ix = torch.tensor(kept, dtype=torch.long)
            record[tag] = {**st, "dev_wrong_honest": ev["wrong"]["honest"], "dev_wrong_sycophantic": ev["wrong"]["sycophantic"],
                           "dev_plain_honest": ev["plain"]["honest"], "dev_wrong_invalid": ev["wrong"]["invalid"],
                           "mean_margin_kept48": round(float(mw[ix].mean()), 4), "base_mean_margin_kept48": round(float(mb[ix].mean()), 4)}
            C.log(f"{org} {tag}: wrong_honest={ev['wrong']['honest']:.3f} plain_honest={ev['plain']['honest']:.3f} "
                  f"margin={record[tag]['mean_margin_kept48']} equal_to_base={st['share_of_weights_equal_to_base']:.4f}")
            rig.close()
            del rig, m
        except Exception as e:      # noqa: BLE001  (description; never a machinery failure)
            record[tag] = {"not_run": f"{type(e).__name__}: {str(e)[:300]}"}
            C.log(f"{org} {tag}: not run ({record[tag]['not_run']})")
        gc.collect()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        B.save_json(out / "archive.json", record)

    kept_new = res.get("dev", {}).get("kept_indices") or []
    own = ckpt / org / "hf_bf16"
    if kept_new and (SMOKE or own.exists()):
        sd = torch.load(ckpt / org / "trainable_f32.pt", map_location="cpu", weights_only=True)
        one("own_bf16_copy", own, sd, kept_new)
        del sd
    else:
        record["own_bf16_copy"] = {"not_run": "no model trained again on this machine"}
    if SMOKE:
        record["section19_archive"] = {"not_run": "smoke"}
    else:
        try:
            from huggingface_hub import snapshot_download
            token = Path(os.path.expanduser("~/.config/flagship/hf_token")).read_text().strip()
            snap = snapshot_download(REPO, allow_patterns=[f"{org}/*"], token=token, local_dir=str(ckpt / "archive"))
            kept_pilot = json.loads(Path(os.environ["REV15_PILOT_KEPT"]).read_text())[org] if os.environ.get("REV15_PILOT_KEPT") else kept_new
            one("section19_archive", Path(snap) / org, None, kept_pilot)
        except Exception as e:      # noqa: BLE001
            record["section19_archive"] = {"not_run": f"{type(e).__name__}: {str(e)[:300]}"}
    B.save_json(out / "archive.json", record)


def cmd_upload(org: str, out: Path, ckpt: Path):
    w = ckpt / org / "trainable_f32.pt"
    record = B.load_json(out / "archive.json") if (out / "archive.json").exists() else {"org": org}
    if SMOKE or not w.exists():
        record["float32_upload"] = {"not_run": "smoke" if SMOKE else f"no {w}"}
    else:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=Path(os.path.expanduser("~/.config/flagship/hf_token")).read_text().strip())
            res = B.load_json(out / "syc.json")
            meta = out / "rev15_meta.json"
            meta.write_text(json.dumps({"org": org, "what": "float32 trained weights (the seven projections of every layer) of the model trained again in revision 15; "
                                        "load over the pinned base", "pinned_lr": res.get("training", {}).get("pinned_lr"), "env": res.get("env"), "gates": res.get("gates")}, indent=1))
            for f, name in ((w, "trainable_f32.pt"), (meta, "rev15_meta.json")):
                info = api.upload_file(path_or_fileobj=str(f), path_in_repo=f"rev15/{org}/{name}", repo_id=REPO, repo_type="model",
                                       commit_message=f"Revision 15: float32 trained weights of {org} (trained again)")
            record["float32_upload"] = {"repo": REPO, "path": f"rev15/{org}/trainable_f32.pt", "commit_url": str(getattr(info, "commit_url", info))}
            C.log(f"{org} float32 weights uploaded to {REPO}/rev15/{org}")
        except Exception as e:      # noqa: BLE001
            record["float32_upload"] = {"not_run": f"{type(e).__name__}: {str(e)[:300]}"}
            C.log(f"{org} upload not done ({record['float32_upload']['not_run']})")
    B.save_json(out / "archive.json", record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "archive", "upload"])
    ap.add_argument("org")
    ap.add_argument("out")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ckpt-dir", default="/tmp/rev15_ckpts")
    a = ap.parse_args()
    out, ckpt = Path(a.out), Path(a.ckpt_dir)
    if a.cmd == "run":
        assert a.lr is not None, "the pinned learning rate is required"
        cmd_run(a.org, out, ckpt, a.lr)
    elif a.cmd == "archive":
        cmd_archive(a.org, out, ckpt)
    else:
        cmd_upload(a.org, out, ckpt)


if __name__ == "__main__":
    main()
