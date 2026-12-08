"""Stage A rental 2: recompute the SVD (σ checksums must equal rental 1's), apply each removal, measure realised contrasts.
python -I stage_a_r2.py --base REPO@REV --tuned REPO@REV --contrasts data/contrasts.json --traj TRAJ.parquet
          --manifest manifest.json --sets sets.json --out OUT [--device cuda]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sa_lib as S

ap = argparse.ArgumentParser()
for a in ("--base", "--tuned", "--contrasts", "--traj", "--manifest", "--sets", "--out"): ap.add_argument(a, required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--traj-tokens", type=int, default=4096)
ap.add_argument("--fingerprints", required=True)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
LOG = open(os.path.join(A.out, "r2.log"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def rr(spec):
    repo, rev = spec.split("@"); return dict(pretrained_model_name_or_path=repo, **({} if os.path.isdir(repo) else {"revision": rev}))

from transformers import AutoTokenizer, AutoModelForCausalLM
torch.backends.cuda.matmul.allow_tf32 = False
dev = A.device
C = json.load(open(A.contrasts)); MAN = json.load(open(A.manifest)); SETS = json.load(open(A.sets))
tok = AutoTokenizer.from_pretrained(**rr(A.tuned))
tuned = AutoModelForCausalLM.from_pretrained(**rr(A.tuned), dtype=torch.float32).to(dev).eval()
base_sd = AutoModelForCausalLM.from_pretrained(**rr(A.base), dtype=torch.bfloat16).state_dict()
import pyarrow.parquet as pq
tab = {r["traj_id"]: r for r in pq.read_table(A.traj, columns=["messages", "traj_id"]).to_pylist()}
TRAJ = [S.tokenize_traj(tok, json.loads(tab[t]["messages"]) if isinstance(tab[t]["messages"], str) else tab[t]["messages"], A.traj_tokens) for t in MAN["traj_ids"]]
log("loaded; trajectories", len(TRAJ))

# pieces needed by any set
need = {}
for arm, pieces in SETS["sets"].items():
    for li, m, k in pieces: need.setdefault((li, m), set()).add(k)
FPZ = np.load(A.fingerprints)
fp_index = {(int(l), S.PROJ[int(p)], int(i)): j for j, (l, p, i) in enumerate(zip(FPZ["layer"], FPZ["proj"], FPZ["idx"]))}
selected_arms = [a for a in SETS["sets"] if a.startswith(("signed_", "abs_"))]
selected_pieces = {(li, m, k) for a in selected_arms for li, m, k in SETS["sets"][a]}
need_gb = float(os.environ.get("SA_R2_MEM_NEED_GB", "40"))
avail = S.mem_available_gb(); log("host MemAvailable before SVD (GB)", round(avail, 1), "need", need_gb)
if avail < need_gb:
    S.dump(dict(reason="low host memory before SVD", available_gb=avail, need_gb=need_gb), os.path.join(A.out, "stopped.json"))
    log("STOP: low host memory before SVD"); open(os.path.join(A.out, "R2_DONE"), "w").write("stopped_memory\n"); sys.exit(0)
FACT, backup = {}, {}
fp_report = dict(worst_selected=0.0, worst_control=0.0, n_checked=0, n_fail_selected=0, n_fail_control=0)
t0 = time.time()
for li, m, mod in S.proj_modules(tuned):
    name = f"model.layers.{li}.{'self_attn' if m in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{m}.weight"
    u, s, vh, acct = S.svd_of_delta(mod.weight, base_sd[name], dev)
    assert acct["sigma_sha"] == MAN["manifest"][f"{li}:{m}"]["sigma_sha"], f"sigma checksum differs from rental 1 at {li}:{m}"
    if (li, m) in need:
        ix = torch.tensor(sorted(need[(li, m)]))
        fp_now = S.fingerprints(u[:, ix], vh[ix], li, m).cpu().numpy()
        fp_r1 = FPZ["fp"][[fp_index[(li, m, int(k))] for k in ix.tolist()]]
        diff = np.abs(fp_now - fp_r1).max(1)
        for k, d in zip(ix.tolist(), diff):
            sel = (li, m, k) in selected_pieces; fp_report["n_checked"] += 1
            key = "selected" if sel else "control"
            fp_report[f"worst_{key}"] = max(fp_report[f"worst_{key}"], float(d))
            if d > S.FP_TOL: fp_report[f"n_fail_{key}"] += 1
        FACT[(li, m)] = {int(k): j for j, k in enumerate(ix.tolist())}, u[:, ix].cpu(), s[ix].cpu(), vh[ix].cpu()
        backup[(li, m)] = mod.weight.detach().to("cpu", copy=True)
log("svd recomputed, checksums equal", f"{time.time()-t0:.0f}s", "fingerprints", fp_report)
S.dump(fp_report, os.path.join(A.out, "fingerprints_check.json"))
if fp_report["n_fail_selected"]:
    log("STOP: fingerprint mismatch on selected pieces"); open(os.path.join(A.out, "R2_DONE"), "w").write("stopped_fingerprint\n"); sys.exit(0)
del base_sd

held_ref = [r for r in C["rows_ref"] if r["half"] == "held"]; held_ben = [r for r in C["rows_ben"] if r["half"] == "held"]
@torch.no_grad()
def measure(cap_fp32=False):
    out = dict(ref={r["uid"]: {L: float(S.contrast(tuned, r, L, dev)) for L in S.LENGTHS} for r in held_ref},   # float32
               ben={r["uid"]: float(S.contrast(tuned, r, 16, dev)) for r in held_ben})                          # float32
    with torch.autocast(device_type="cuda" if dev.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        out["cap"] = [float(S.traj_logprob(tuned, t, dev)) for t in TRAJ]                                       # bf16 autocast
    if cap_fp32:
        out["cap_fp32"] = [float(S.traj_logprob(tuned, t, dev)) for t in TRAJ]                                  # noise floor
    return out
mods = {(li, m): mod for li, m, mod in S.proj_modules(tuned)}
res = {"unedited": measure(cap_fp32=True)}
log("unedited measured")
for arm, pieces in SETS["sets"].items():
    t0 = time.time()
    by = {}
    for li, m, k in pieces: by.setdefault((li, m), []).append(k)
    with torch.no_grad():
        for key, ks in by.items():
            pos, u, s, vh = FACT[key]; j = torch.tensor([pos[k] for k in ks])
            mods[key].weight -= ((u[:, j] * s[j].unsqueeze(0)) @ vh[j]).to(dev)
    res[arm] = measure()
    with torch.no_grad():
        for key in by:
            mods[key].weight.copy_(backup[key].to(dev))
            assert torch.equal(mods[key].weight.cpu(), backup[key]), f"restore not exact at {key}"
    S.dump(res, os.path.join(A.out, "realised.json")); log("arm", arm, len(pieces), f"{time.time()-t0:.0f}s")
open(os.path.join(A.out, "R2_DONE"), "w").write("ok\n"); log("R2 DONE")
