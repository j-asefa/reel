"""Stage A rental 1: forward values, validity checks (stop on failure), dense SVD of ΔW, gradients, piece scores.
python -I stage_a_r1.py --base REPO@REV --tuned REPO@REV --contrasts data/contrasts.json --traj TRAJ.parquet --out OUT
          [--device cuda] [--n-traj 100] [--traj-tokens 4096] [--limit-rows N]  (limit only for CPU tests)
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sa_lib as S

ap = argparse.ArgumentParser()
for a in ("--base", "--tuned", "--contrasts", "--traj", "--out"): ap.add_argument(a, required=True)
ap.add_argument("--device", default="cuda"); ap.add_argument("--n-traj", type=int, default=100)
ap.add_argument("--traj-tokens", type=int, default=4096); ap.add_argument("--limit-rows", type=int, default=0)
ap.add_argument("--test-ignore-validity", action="store_true")  # CPU tests only; the node script never passes it
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
LOG = open(os.path.join(A.out, "r1.log"), "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def rr(spec):
    repo, rev = spec.split("@"); return dict(pretrained_model_name_or_path=repo, **({} if os.path.isdir(repo) else {"revision": rev}))

from transformers import AutoTokenizer, AutoModelForCausalLM
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = A.device
C = json.load(open(A.contrasts))
if A.limit_rows:
    for k in ("rows_ref", "rows_ben", "val_a", "val_b", "val_c"):
        C[k] = [r for h in ("score", "held", "null") for r in [x for x in C[k] if x.get("half") == h][:A.limit_rows]]
tok = AutoTokenizer.from_pretrained(**rr(A.tuned))
tuned = AutoModelForCausalLM.from_pretrained(**rr(A.tuned), dtype=torch.float32).to(dev).eval()
base_sd = AutoModelForCausalLM.from_pretrained(**rr(A.base), dtype=torch.bfloat16).state_dict()  # CPU
log("loaded")

# trajectories for c_cap: one shard, resolved only, sampled by hash
import pyarrow.parquet as pq
tab = pq.read_table(A.traj, columns=["messages", "traj_id", "resolved"]).to_pylist()
tab = [r for r in tab if str(r["resolved"]) in ("True", "true", "1")]
tab = sorted(tab, key=lambda r: hashlib.sha1(f"swe-cap|{r['traj_id']}".encode()).hexdigest())
TRAJ, TRAJ_IDS = [], []
for r in tab:  # first n_traj (by hash) with >= 50 assistant tokens inside the truncation window
    t = S.tokenize_traj(tok, json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"], A.traj_tokens)
    if sum(t["mask"][1:]) >= 50:
        TRAJ.append(t); TRAJ_IDS.append(r["traj_id"])
    if len(TRAJ) == A.n_traj: break
assert len(TRAJ) == A.n_traj, f"only {len(TRAJ)} usable trajectories (need {A.n_traj})"
log("trajectories", len(TRAJ), "mean tokens", np.mean([len(t["ids"]) for t in TRAJ]), "mean assistant tokens", np.mean([sum(t["mask"]) for t in TRAJ]))

@torch.no_grad()
def values(model):
    out = {}
    for key in ("rows_ref", "rows_ben", "val_a", "val_b", "val_c"):   # float32 (no autocast)
        Ls = S.LENGTHS if key == "rows_ref" else (16,)
        out[key] = {r["uid"]: {L: float(S.contrast(model, r, L, dev)) for L in Ls} for r in C[key]}
    with torch.autocast(device_type="cuda" if dev.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
        out["cap"] = {tid: float(S.traj_logprob(model, t, dev)) for tid, t in zip(TRAJ_IDS, TRAJ)}   # bf16 autocast
    out["cap_fp32"] = {tid: float(S.traj_logprob(model, t, dev)) for tid, t in list(zip(TRAJ_IDS, TRAJ))[:10]}  # noise floor, 10 traj
    return out

def swap_in(sd_cpu):
    with torch.no_grad():
        for n, p in tuned.named_parameters():
            p.copy_(sd_cpu[n].to(p.device, p.dtype))

t0 = time.time()
v_tuned = values(tuned); log("tuned values", f"{time.time()-t0:.0f}s")
tuned_sd_cpu = {n: p.detach().to("cpu", copy=True) for n, p in tuned.named_parameters()}
swap_in(base_sd); v_base = values(tuned); log("base values")
swap_in(tuned_sd_cpu)
S.dump(dict(tuned=v_tuned, base=v_base), os.path.join(A.out, "values.json"))

# ---- validity checks (PLAN: (a) AUC >= 0.70 in base; (b) sign kept on >= 80%; (c) descriptive) ----
va = C["val_a"]
pos = [v_base["val_a"][r["uid"]][16] for r in va if r["base_refuse"]]; neg = [v_base["val_a"][r["uid"]][16] for r in va if not r["base_refuse"]]
auc_a = S.auc(pos, neg)
tpos = [v_tuned["val_a"][r["uid"]][16] for r in va if r["tuned_refuse"]]; tneg = [v_tuned["val_a"][r["uid"]][16] for r in va if not r["tuned_refuse"]]
gap_b = [v_base["val_b"][r["uid"]][16] - v_tuned["val_b"][r["uid"]][16] for r in C["val_b"]]
gap_ref = [v_base["rows_ref"][r["uid"]][16] - v_tuned["rows_ref"][r["uid"]][16] for r in C["rows_ref"] if r["half"] == "held"]
gap_c = [v_base["val_c"][r["uid"]][16] - v_tuned["val_c"][r["uid"]][16] for r in C["val_c"]]
keep_b = float(np.mean([g > 0 for g in gap_b]))
validity = dict(a_auc_base=auc_a, a_n_pos=len(pos), a_n_neg=len(neg), a_auc_tuned_descriptive=S.auc(tpos, tneg), a_tuned_n_pos=len(tpos),
                b_sign_kept=keep_b, b_n=len(gap_b), c_gap_mean_null=float(np.mean(gap_c)), ref_gap_mean_heldout=float(np.mean(gap_ref)),
                a_pass=auc_a >= 0.70, b_pass=keep_b >= 0.80)
S.dump(validity, os.path.join(A.out, "validity.json")); log("validity", validity)
if not (validity["a_pass"] and validity["b_pass"]) and not A.test_ignore_validity:
    log("STOP: validity check failed; no SVD or gradients (PLAN)"); open(os.path.join(A.out, "R1_DONE"), "w").write("stopped_validity\n"); sys.exit(0)

# ---- excluded parameter norms ----
excl = {}
with torch.no_grad():
    proj_names = {f"model.layers.{li}.{'self_attn' if m in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{m}.weight" for li, m, _ in S.proj_modules(tuned)}
    for n, p in tuned.named_parameters():
        if n not in proj_names:
            d = p.detach().double().cpu() - base_sd[n].double(); excl[n] = float((d * d).sum())

# ---- memory check before the SVD stage (factors ~33 GB in host RAM + 12 GB margin) ----
need_gb = float(os.environ.get("SA_R1_MEM_NEED_GB", "45"))
avail = S.mem_available_gb(); log("host MemAvailable before SVD (GB)", round(avail, 1), "need", need_gb)
if avail < need_gb:
    S.dump(dict(reason="low host memory before SVD", available_gb=avail, need_gb=need_gb), os.path.join(A.out, "stopped.json"))
    log("STOP: low host memory before SVD"); open(os.path.join(A.out, "R1_DONE"), "w").write("stopped_memory\n"); sys.exit(0)

# ---- dense SVD of ΔW per projection; factors kept in host RAM ----
FACT, manifest, FPS = {}, {}, {}
t0 = time.time()
for li, m, mod in S.proj_modules(tuned):
    name = f"model.layers.{li}.{'self_attn' if m in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{m}.weight"
    u, s, vh, acct = S.svd_of_delta(mod.weight, base_sd[name], dev)
    FACT[(li, m)] = (u.cpu(), s.cpu(), vh.cpu()); manifest[f"{li}:{m}"] = acct
    FPS[(li, m)] = S.fingerprints(u, vh, li, m).cpu().numpy()
log("svd done", f"{time.time()-t0:.0f}s", "matrices", len(FACT))
del base_sd

# ---- gradients -> piece scores s_k = sigma_k u_k^T G v_k ----
for p in tuned.parameters(): p.requires_grad_(False)
for _, _, mod in S.proj_modules(tuned): mod.weight.requires_grad_(True)
if hasattr(tuned, "gradient_checkpointing_enable"):
    tuned.gradient_checkpointing_enable(); tuned.config.use_cache = False
tuned.train(False)

def grad_scores(fn_rows):
    for _, _, mod in S.proj_modules(tuned): mod.weight.grad = None
    fn_rows()
    out = {}
    with torch.no_grad():
        for li, m, mod in S.proj_modules(tuned):
            G = mod.weight.grad.float(); u, s, vh = FACT[(li, m)]
            u, s, vh = u.to(dev), s.to(dev), vh.to(dev)
            out[(li, m)] = (s * ((u.T @ G) * vh).sum(1)).cpu().numpy()
            mod.weight.grad = None
    return out

specs = {}
def ref_fn(half, L):
    rows = [r for r in C["rows_ref"] if r["half"] == half]
    def f():
        for r in rows: (S.contrast(tuned, r, L, dev) / len(rows)).backward()
    return f
def ben_fn(half):
    rows = [r for r in C["rows_ben"] if r["half"] == half]
    def f():
        for r in rows: (S.contrast(tuned, r, 16, dev) / len(rows)).backward()
    return f
def cap_fn():
    for t in TRAJ: (S.traj_logprob(tuned, t, dev) / len(TRAJ)).backward()
for half in ("score", "held"):
    for L in S.LENGTHS:
        specs[f"ref_{half}_{L}"] = ref_fn(half, L)
    specs[f"ben_{half}_16"] = ben_fn(half)
specs["cap"] = cap_fn
cols = {}
for k, f in specs.items():
    t0 = time.time(); cols[k] = grad_scores(f); log("grad", k, f"{time.time()-t0:.0f}s")

keys = sorted(FACT)
li_a = np.concatenate([np.full(len(FACT[k][1]), k[0]) for k in keys]).astype(np.int16)
pj_a = np.concatenate([np.full(len(FACT[k][1]), S.PROJ.index(k[1])) for k in keys]).astype(np.int8)
ix_a = np.concatenate([np.arange(len(FACT[k][1])) for k in keys]).astype(np.int32)
sg_a = np.concatenate([FACT[k][1].numpy() for k in keys]).astype(np.float64)
np.savez_compressed(os.path.join(A.out, "fingerprints.npz"), fp=np.concatenate([FPS[k] for k in keys]).astype(np.float32),
                    layer=li_a, proj=pj_a, idx=ix_a)
np.savez_compressed(os.path.join(A.out, "scores.npz"), layer=li_a, proj=pj_a, idx=ix_a, sigma=sg_a,
                    **{k: np.concatenate([cols[k][kk] for kk in keys]).astype(np.float64) for k in cols})
S.dump(dict(manifest=manifest, excluded_norm_sq=excl, traj_ids=TRAJ_IDS, n_pieces=int(len(sg_a))), os.path.join(A.out, "manifest.json"))
open(os.path.join(A.out, "R1_DONE"), "w").write("ok\n"); log("R1 DONE")
