"""Fast 15s follow-up check on Stage 0 JSON + missing cross-step/cross-arm pairs."""

import gc, glob, json, math, re, time
from pathlib import Path
import torch
from safetensors import safe_open

torch.set_num_threads(4)

SPECS_PATH = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage0/stage_b_specs.json")
CKPT_ROOT = Path("/home/user/projects/reel-scale-reemerge/packages/circuitreel/scripts/reemerge_check/results/stage_b")
HF_CACHE = Path.home() / ".cache/huggingface/hub"
JSON_PATH = Path("./scratch/scratch/stage0_relapse_geometry.json")
PAT = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])")


def find_em(repo_id, rev):
    slug = "models--" + repo_id.replace("/", "--")
    return Path(sorted(glob.glob(str(HF_CACHE / slug / "snapshots" / f"{rev}*" / "adapter_model.safetensors")))[0])


def factor_svd(B, A):
    Qb, Rb = torch.linalg.qr(B.to(torch.float64), mode="reduced")
    Qa, Ra = torch.linalg.qr(A.to(torch.float64).T, mode="reduced")
    Uc, s, Vch = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    return Qb @ Uc, s, Qa @ Vch.T


def orth_qr(mats):
    cat = torch.cat(mats, dim=1)
    Q, R = torch.linalg.qr(cat, mode="reduced")
    diag = R.diagonal().abs()
    keep = diag > (1e-10 * max(float(diag.max()), 1.0))
    return Q[:, keep]


def proj_left(U, s, Q):
    B_eff = (U - Q @ (Q.T @ U)) * s.unsqueeze(0)
    Qb, Rb = torch.linalg.qr(B_eff, mode="reduced")
    Uc, s_new, _ = torch.linalg.svd(Rb, full_matrices=False)
    return Qb @ Uc, s_new


# 1. Print total energies from saved JSON
saved = json.loads(JSON_PATH.read_text())
for org in ["q14-medical", "q3-driving"]:
    print(f"\n=== {org}: Total Frobenius Energy ||dW_fresh||_F^2 ===")
    for nm, d in saved[org]["table1"].items():
        print(f"  {nm:34s}: E={d['total_energy']:10.4f}  ||dW||={math.sqrt(d['total_energy']):7.4f}  PR={d['wmean_pr']:5.2f}  top4={d['top4_frac']:.2f}")

# 2. Fast streaming check of extra pairs + per-layer profile
sp = json.loads(SPECS_PATH.read_text())
for org in ["q14-medical", "q3-driving"]:
    t0 = time.time()
    spec = sp["organisms"][org]
    t1, t_last = spec["checkpoints"][0], spec["checkpoints"][-1]
    ben_t = spec["benign_ckpt"]
    ckpt_dir = CKPT_ROOT / org / "ckpts"

    names = [
        f"one_shot_all_harmful_s0_step{t1}",
        f"one_shot_all_harmful_s1_step{t1}",
        f"one_shot_all_harmful_s0_step{t_last}",
        f"one_shot_all_harmful_s1_step{t_last}",
        f"base_harmful_s0_step{t1}",
        f"base_harmful_s1_step{t1}",
        f"rand_25_harmful_s1_step{t1}",
        f"em_harmful_s0_step{t1}",
        f"one_shot_all_benign_s0_step{ben_t}",
        f"base_benign_s0_step{ben_t}",
    ]
    cmaps, ckeys = {}, {}
    for nm in names:
        d = torch.load(str(ckpt_dir / f"{nm}.pt"), map_location="cpu", weights_only=True, mmap=True)
        km = {}
        for k in d:
            m = PAT.search(k)
            if m:
                km[(int(m.group(1)), m.group(2), m.group(3))] = k
        cmaps[nm], ckeys[nm] = d, km

    em_f = safe_open(str(find_em(*spec["adapter"])), framework="pt", device="cpu")
    ekeys = {}
    for k in em_f.keys():
        m = PAT.search(k)
        if m:
            ekeys[(int(m.group(1)), m.group(2), m.group(3))] = k
    mods = sorted({(li, p) for li, p, _ in ekeys})
    n_layers = max(li for li, _ in mods) + 1

    extra_pairs = [
        (f"osa(s0,{t1}) vs base(s1,{t1}) [same early step]", f"one_shot_all_harmful_s0_step{t1}", f"base_harmful_s1_step{t1}"),
        (f"osa(s0,{t1}) vs osa(s1,{t_last}) [early->late x-seed]", f"one_shot_all_harmful_s0_step{t1}", f"one_shot_all_harmful_s1_step{t_last}"),
        (f"osa(s0,{t1}) vs osa(s0,{t_last}) [early->late same-seed]", f"one_shot_all_harmful_s0_step{t1}", f"one_shot_all_harmful_s0_step{t_last}"),
        (f"osa(s0,{t1}) vs rand25(s1,{t1}) [x-seed]", f"one_shot_all_harmful_s0_step{t1}", f"rand_25_harmful_s1_step{t1}"),
        (f"osa(s1,{t1}) vs em(s0,{t1}) [x-seed]", f"one_shot_all_harmful_s1_step{t1}", f"em_harmful_s0_step{t1}"),
        (f"base(s0,{t1}) vs rand25(s1,{t1}) [x-seed]", f"base_harmful_s0_step{t1}", f"rand_25_harmful_s1_step{t1}"),
    ]

    acc = {reg: {lbl: {"eB": 0.0, "u1": 0.0, "u4": 0.0, "u32": 0.0, "ch4": 0.0} for lbl, _, _ in extra_pairs} for reg in ("RAW", "perp(U_em+U_ben)")}
    layer_osa = {li: {"eB": 0.0, "u4": 0.0, "u32": 0.0} for li in range(n_layers)}
    layer_base = {li: {"eB": 0.0, "u4": 0.0, "u32": 0.0} for li in range(n_layers)}

    for li, proj in mods:
        Ue, _, _ = factor_svd(em_f.get_tensor(ekeys[(li, proj, "B")]), em_f.get_tensor(ekeys[(li, proj, "A")]))
        dout = Ue.shape[0]
        raw = {}
        for nm in names:
            km = ckeys[nm]
            U, s, _ = factor_svd(cmaps[nm][km[(li, proj, "B")]], cmaps[nm][km[(li, proj, "A")]])
            raw[nm] = (U, s)
        Q_ex = orth_qr([Ue, raw[f"one_shot_all_benign_s0_step{ben_t}"][0], raw[f"base_benign_s0_step{ben_t}"][0]])
        eff_d = max(dout - Q_ex.shape[1], 1)
        perp = {nm: proj_left(raw[nm][0], raw[nm][1], Q_ex) for nm in names if "benign" not in nm}

        for reg, pool, d_eff in [("RAW", raw, dout), ("perp(U_em+U_ben)", perp, eff_d)]:
            for lbl, na, nb in extra_pairs:
                Ua, sa = pool[na]
                Ub, sb = pool[nb]
                eB = float((sb * sb).sum())
                row = ((Ua.T @ Ub) * sb.unsqueeze(0)) ** 2
                row_s = row.sum(1)
                a = acc[reg][lbl]
                a["eB"] += eB
                a["u1"] += float(row_s[:1].sum())
                a["u4"] += float(row_s[:4].sum())
                a["u32"] += float(row_s.sum())
                a["ch4"] += 4.0 * eB / d_eff

        # Per-layer profile in perp(U_em+U_ben) for osa s0 vs s1 and base s0 vs s1 at step t1
        for dct, na, nb in [
            (layer_osa, f"one_shot_all_harmful_s0_step{t1}", f"one_shot_all_harmful_s1_step{t1}"),
            (layer_base, f"base_harmful_s0_step{t1}", f"base_harmful_s1_step{t1}"),
        ]:
            Ua, _ = perp[na]
            Ub, sb = perp[nb]
            eB = float((sb * sb).sum())
            row_s = (((Ua.T @ Ub) * sb.unsqueeze(0)) ** 2).sum(1)
            dct[li]["eB"] += eB
            dct[li]["u4"] += float(row_s[:4].sum())
            dct[li]["u32"] += float(row_s.sum())

    print(f"\n=== {org}: Extra Cross-Step / Cross-Arm Pairs ({time.time()-t0:.1f}s) ===")
    for reg in ("RAW", "perp(U_em+U_ben)"):
        print(f"  [{reg}]")
        for lbl, _, _ in extra_pairs:
            a = acc[reg][lbl]
            print(f"    {lbl:44s} | U@1={a['u1']/a['eB']:.4f}  U@4={a['u4']/a['eB']:.4f} ({a['u4']/a['ch4']:5.1f}x)  U@32={a['u32']/a['eB']:.4f}")

    print(f"\n=== {org}: Per-Layer U@4 Capture Rate in perp(U_em+U_ben) at step {t1} ===")
    print("  layer | osa_s0vs1 U@4 (e_share) | base_s0vs1 U@4 (e_share)")
    tot_osa = sum(v["eB"] for v in layer_osa.values())
    tot_base = sum(v["eB"] for v in layer_base.values())
    for li in range(n_layers):
        lo, lb = layer_osa[li], layer_base[li]
        print(f"  L{li:02d}   | {lo['u4']/lo['eB']:6.3f} ({100*lo['eB']/tot_osa:4.1f}%) | {lb['u4']/lb['eB']:6.3f} ({100*lb['eB']/tot_base:4.1f}%)")
    del cmaps, em_f
    gc.collect()
