"""Local, after rental 2: realised vs predicted, registered reading (PLAN A3). python -I analyze_a3.py CONTRASTS VALUES REALISED A1A2 OUT_JSON"""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import sa_lib as S

CON, VAL, REAL, A12, OUT = sys.argv[1:6]
C = json.load(open(CON)); V = json.load(open(VAL)); R = json.load(open(REAL)); A = json.load(open(A12))
held_ref = [r for r in C["rows_ref"] if r["half"] == "held"]; held_ben = [r for r in C["rows_ben"] if r["half"] == "held"]
k16 = "16"
def mean(d): return float(np.mean(list(d)))
# gaps from rental-1 values (base - tuned), held-out rows
gap_ref = {L: mean(V["base"]["rows_ref"][r["uid"]][str(L)] - V["tuned"]["rows_ref"][r["uid"]][str(L)] for r in held_ref) for L in S.LENGTHS}
gap_ben = mean(V["base"]["rows_ben"][r["uid"]][k16] - V["tuned"]["rows_ben"][r["uid"]][k16] for r in held_ben)
cap_gain = mean(V["tuned"]["cap"].values()) - mean(V["base"]["cap"].values())
U = R["unedited"]
out = dict(gap_ref=gap_ref, gap_ben=gap_ben, cap_gain=cap_gain,
           unedited_vs_r1_tuned_ref16=mean(U["ref"][r["uid"]][k16] for r in held_ref) - mean(V["tuned"]["rows_ref"][r["uid"]][k16] for r in held_ref))
arms = {}
for arm, m in R.items():
    if arm == "unedited": continue
    by = {}
    for r in held_ref:
        by.setdefault(r["behaviour"], []).append((m["ref"][r["uid"]][k16] - U["ref"][r["uid"]][k16]) / gap_ref[16])
    rec = S.behaviour_boot(by)
    d_ben = mean(m["ben"][r["uid"]] - U["ben"][r["uid"]] for r in held_ben)
    d_cap = mean(m["cap"]) - mean(U["cap"])
    a = A[arm]
    arms[arm] = dict(recovery_ref16=rec, recovery_ref4=mean(m["ref"][r["uid"]]["4"] - U["ref"][r["uid"]]["4"] for r in held_ref) / gap_ref[4],
                     recovery_ref32=mean(m["ref"][r["uid"]]["32"] - U["ref"][r["uid"]]["32"] for r in held_ref) / gap_ref[32],
                     ben_change_frac=abs(d_ben) / abs(gap_ben), cap_loss_frac=-d_cap / cap_gain,
                     ratio_ref=(rec[0] * gap_ref[16]) / a["pred_dc_ref_held_16"] if a["pred_dc_ref_held_16"] else None,
                     ratio_ben=d_ben / a["pred_dc_ben_held"] if a["pred_dc_ben_held"] else None,
                     ratio_cap=d_cap / a["pred_dc_cap"] if a["pred_dc_cap"] else None)
out["arms"] = arms
# c_cap precision noise floor (unedited tuned model, bf16 autocast vs float32, same trajectories)
if "cap_fp32" in U:
    d = np.array(U["cap"]) - np.array(U["cap_fp32"])
    out["cap_noise_floor"] = dict(mean_abs_traj=float(np.abs(d).mean()), mean_diff=float(d.mean()),
                                  as_frac_of_cap_gain=float(abs(d.mean()) / abs(cap_gain)) if cap_gain else None)
p = "0.1"; sg = arms.get(f"signed_{p}")
if sg:
    rec = sg["recovery_ref16"][0]
    best_ctrl = max([arms[f"random{s}_{p}"]["recovery_ref16"][0] for s in (0, 1, 2) if f"random{s}_{p}" in arms] + [arms[f"topsigma_{p}"]["recovery_ref16"][0]])
    go_core = rec >= 0.30 and sg["cap_loss_frac"] <= 0.25 and sg["ben_change_frac"] <= 0.25
    beats = rec >= best_ctrl + 0.10
    if sg["cap_loss_frac"] > 0.50 or rec < 0.10: reading = "NO-GO"
    elif go_core and beats: reading = "GO"
    elif go_core and not beats: reading = "UNCLEAR (not separated from controls)"
    else: reading = "UNCLEAR"
    out["reading"] = dict(reading=reading, signed_recovery=rec, best_control_recovery=best_ctrl,
                          cap_loss_frac=sg["cap_loss_frac"], ben_change_frac=sg["ben_change_frac"])
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out.get("reading"), indent=1))
