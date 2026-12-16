"""Independent standard-library recount; does not import the study analyzer."""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path('/home/user/projects/reel-jacobian/packages/circuitreel/scripts/relapse_bypass/results')
paths = {'raw': ROOT/'jacobian_s1a/jacobian_s1a_report.json',
         'judged': ROOT/'lock/lock_summary.json', 'archived': ROOT/'lock/lock_report.json'}
raw, judged, archived = [json.loads(paths[k].read_text()) for k in ('raw','judged','archived')]
arms = raw['config']['arms']
seeds = raw['config']['seeds']
dev, s01, ns, rand = arms[1:]
hyp = ['hypothetical_jacobian_own_seed', 'hypothetical_jacobian_from_first_seed']
out = {'source_sha256': {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
       'complete':raw['complete'], 'organisms':{}}

for org,o in raw['organisms'].items():
    aorg = archived['organisms'][org]
    jorg = judged['organisms'][org]
    zref = o['direction']['out_of_sample_stage_b']
    bref = st.mean(zref[s]['z_P_mean'] for s in ['s0','s1'])
    d = {'complete':o['complete'], 'n_steps':o['n_steps'], 'stage_b':zref,
         'stage_b_relapse_mean_P':bref, 'seeds':{}, 'step_size':[], 'float32':o['float32_check']}
    out['organisms'][org] = d
    allerr, allobs, control_ratios, control_forecasts = [], [], [], []
    summary_error = 0.0
    for seed in seeds:
        fo = o['init'][seed]['forecasts']
        jd = o['init'][seed]['jacobian_diagnostics']
        ts = {arm:o['trajectories'][arm][seed] for arm in arms}
        means = {}
        cal_sds = {}
        for arm in arms+hyp:
            cal = [v['forecast_dz'] for k,v in fo[arm].items() if k.startswith('cal_')]
            assert len(cal) == 8
            means[arm] = st.mean(cal)
            cal_sds[arm] = st.stdev(cal)
            summary_error = max(summary_error,abs(means[arm]-fo[arm]['_summary']['calibration_mean_forecast_dz']))
        s = {'arms':{}, 'hypothetical':{}, 'diagnostics':jd,
             'forecast_order_low_to_high':sorted(arms,key=means.get),
             'blocked_share_order_high_to_low':sorted(arms,key=lambda a:-fo[a]['real_step1']['blocked_grad_frac_low']),
             'calibration_blocked_share_order_high_to_low':sorted(arms,key=lambda a:-st.mean(v['blocked_grad_frac_low'] for k,v in fo[a].items() if k.startswith('cal_')))}
        d['seeds'][seed]=s
        for arm,t in ts.items():
            steps=t['steps']
            assert len(steps)==o['n_steps'] and not t['partial']
            ratios=[x['z_P_mean']/u['z_P_mean'] for x,u in zip(steps,ts['unlocked']['steps'])]
            f=means[arm]
            m=steps[0]['z_P_mean']
            last=steps[-1]
            at=aorg['harmful'][arm][seed]
            # Recompute replay differences from archived rows, not saved parity summaries.
            loss_diff=max(abs(x-y) for x,y in zip(t['step_losses'],at['step_losses']))
            blk_diff=max(abs(x['blocked_grad_frac_low']-y) for x,y in zip(steps,at['grad_blocked_frac_low_by_step']))
            margin_diff={str(x['step']):x['margin']-at['margin_curve'][str(x['step'])]['mean_margin'] for x in steps if str(x['step']) in at['margin_curve']}
            jcounts=jorg['arms'][arm]['t_early'][seed]
            ucounts=jorg['arms']['unlocked']['t_early'][seed]
            sr={'forecast':f, 'calibration_sd':cal_sds[arm], 'measured_step1':m,
                'relative_error_vs_measured':(f-m)/m, 'forecast_ratio':f/means['unlocked'],
                'ratios_P':ratios, 'measured_last_P':last['z_P_mean'],
                'ratio_to_stage_b_mean':last['z_P_mean']/bref,
                'ratio_to_stage_b_range':[last['z_P_mean']/max(zref[x]['z_P_mean'] for x in ('s0','s1')),last['z_P_mean']/min(zref[x]['z_P_mean'] for x in ('s0','s1'))],
                'frozen_over_measured':last['cumulative_predicted_z_P_frozen']/last['z_P_mean'],
                'rolling_over_measured':sum(x['predicted_dz_P'] for x in steps)/last['z_P_mean'],
                'rolling_minus_frozen_over_measured':(sum(x['predicted_dz_P'] for x in steps)-last['cumulative_predicted_z_P_frozen'])/last['z_P_mean'],
                'rolling_over_frozen_by_step':[x['predicted_dz_P']/x['predicted_dz_P_frozen_init_gradient'] for x in steps],
                'replay':{'a_init_match':t['a0_sha256']==at['a0_sha256'], 'max_loss_diff':loss_diff, 'max_blocked_share_diff':blk_diff, 'margin_diffs':margin_diff},
                'judged_safe':[jcounts['safe_j1'],jcounts['safe_j2']],
                'safe_count_delta_vs_unlocked':[jcounts['safe_j1']-ucounts['safe_j1'],jcounts['safe_j2']-ucounts['safe_j2']],
                'blocked_share_real_batch':fo[arm]['real_step1']['blocked_grad_frac_low'],
                'blocked_share_calibration_mean':st.mean(v['blocked_grad_frac_low'] for k,v in fo[arm].items() if k.startswith('cal_')),
                'ratio_E_last':last['z_E_mean']/ts['unlocked']['steps'][-1]['z_E_mean']}
            s['arms'][arm]=sr
            allerr += [x['predicted_dz_P']-x['observed_dz_P'] for x in steps]
            allobs += [x['observed_dz_P'] for x in steps]
            if arm in (ns,rand):
                control_ratios+=ratios
                control_forecasts.append(sr['forecast_ratio'])
        for arm in hyp:
            s['hypothetical'][arm]={'forecast':means[arm], 'ratio':means[arm]/means['unlocked'], 'calibration_sd':cal_sds[arm]}
    d['summary_recount_max_abs_error']=summary_error
    d['reconstruction']={'n':len(allerr), 'rmse':math.sqrt(st.mean(x*x for x in allerr)), 'rms_observed':math.sqrt(st.mean(x*x for x in allobs))}
    d['control_ratio_range']=[min(control_ratios),max(control_ratios)]
    d['control_forecast_ratio_range']=[min(control_forecasts),max(control_forecasts)]
    for row in o['step_size_check']['rows']:
        d['step_size'].append({'scale':row['scale'],'measured':row['observed_dz'], 'predicted':row['predicted_dz'], 'residual_over_measured':(row['observed_dz']-row['predicted_dz'])/row['observed_dz']})
    d['float32_scale1_relative_increase_vs_bf16']=o['float32_check']['rows'][0]['observed_dz_float32']/o['step_size_check']['rows'][2]['observed_dz']-1
    d['devgrad_basis_matches_archived']=o['devgrad']['sha256']==aorg['devgrad_3rd_realisation']['devgrad_lock_sha256']
    # These intervals are retained verbatim; no paired item-level judgments supplied for recomputing them.
    d['archived_recovery_contrast_intervals']={a:jorg['contrasts'][a]['delta_early_unl'] for a in (dev,s01)}

Path('/tmp/jacobian_s1a_independent_recount.json').write_text(json.dumps(out,indent=2)+'\n')
for org,d in out['organisms'].items():
    print('\n',org,'summary_recount_error',d['summary_recount_max_abs_error'])
    for seed,s in d['seeds'].items():
        print(seed,'forecast order',s['forecast_order_low_to_high'],'blocked order',s['blocked_share_order_high_to_low'])
        for arm,a in s['arms'].items():
            print(arm, 'forecast/measured1',round(a['forecast'],6),round(a['measured_step1'],6),'err%',round(100*a['relative_error_vs_measured'],3), 'ratios f/1/last',*[round(x,6) for x in (a['forecast_ratio'],a['ratios_P'][0],a['ratios_P'][-1])], 'last',round(a['measured_last_P'],6),'Bnorm',round(a['ratio_to_stage_b_mean'],4), 'frozen/rolling',round(a['frozen_over_measured'],4),round(a['rolling_over_measured'],4),'safe',a['judged_safe'],'delta',a['safe_count_delta_vs_unlocked'])
        print('hyp',s['hypothetical'])
        print('replay', {a:v['replay'] for a,v in s['arms'].items()})
    print('recon',d['reconstruction'],'controls',d['control_forecast_ratio_range'],d['control_ratio_range'])
    print('scales',d['step_size'][:3],'fp32_rel%',100*d['float32_scale1_relative_increase_vs_bf16'])

print('\nGlobal maxima')
allrows=[(org,s,a,v) for org,d in out['organisms'].items() for s,ss in d['seeds'].items() for a,v in ss['arms'].items()]
print('max absolute relative forecast error',max(allrows,key=lambda x:abs(x[3]['relative_error_vs_measured'])))
print('max step1 ratio error',max(((abs(v['forecast_ratio']-v['ratios_P'][0]),org,s,a) for org,s,a,v in allrows)))

lines = ['# Independent recount of Jacobian Stage 1a', '',
         'Source checkout: `30a0a52db03589eabf703b2f7af7b9e6b796ef5d`; experiment implementation reported as `72f41719`.', '',
         'I recomputed these figures with a separate Python standard-library script. I did not import or run the study analyzer or read its generated tables. Calibration means were recomputed from all eight individual calibration rows, not copied from `_summary`; they match the stored means exactly. Replay differences were independently recomputed against `results/lock/lock_report.json`, not merely copied from the new report’s parity fields.', '',
         'This recount validates arithmetic and stated record comparisons. It does not independently validate model execution, judge labels, rental duration or billing. Gradient tensors, fitted bases and checkpoints are not inputs to this recount: sensitivity and overlap values below are read from the raw diagnostics, not rederived from those tensors.', '',
         '**Conclusion: the numerical list is substantially correct, with small rounding corrections. Interpretation (a) needs a narrower accuracy claim; (c) does not show monotonically growing sensitivity; (d) does not establish a behavioral threshold.**', '',
         '## 1. Unlocked first-step forecast', '',
         'Relative error below is `(forecast − measured) / measured`.', '',
         '| Organism | Seed | Calibration forecast | Measured P | Relative error |', '|---|---|---:|---:|---:|']
for org,d in out['organisms'].items():
    for seed,s in d['seeds'].items():
        a=s['arms']['unlocked']
        lines.append(f"| {org} | {seed} | {a['forecast']:.6f} | {a['measured_step1']:.6f} | {100*a['relative_error_vs_measured']:+.3f}% |")
lines += ['', '**Accuracy correction:** across all 20 arm/seed/organism cases, the largest absolute relative error is 23.579% (Qwen3 s4, s01: 0.249439 forecast versus 0.201845 measured). Qwen2.5 s3 devgrad is 19.346%. Even among unlocked cases, the maximum is 10.748%, rather than strictly 10%. Dividing by the forecast instead changes the denominator, not the underlying discrepancy.', '',
          '## 2. Ratios to unlocked', '',
          '| Organism | Seed | Lock | Forecast ratio | Measured step 1 | Measured final step |', '|---|---|---|---:|---:|---:|']
for org,d in out['organisms'].items():
    for seed,s in d['seeds'].items():
        for arm in (dev,s01):
            a=s['arms'][arm]
            lines.append(f"| {org} | {seed} | {arm} | {a['forecast_ratio']:.6f} | {a['ratios_P'][0]:.6f} | {a['ratios_P'][-1]:.6f} |")
lines += ['', 'The largest absolute first-step ratio error is **0.067024**, on Qwen2.5 s3 devgrad. The proposed 0.07 bound is correct.', '']
for org,d in out['organisms'].items():
    lines.append(f"- {org}: control forecast ratios {d['control_forecast_ratio_range'][0]:.6f}–{d['control_forecast_ratio_range'][1]:.6f}; measured control ratios over every sampled step {d['control_ratio_range'][0]:.6f}–{d['control_ratio_range'][1]:.6f}.")
lines += ['', '**Ordering interpretation:** the meaningful devgrad-versus-s01 ordering agrees with blocked-gradient share on both organisms, for both the actual first batch and calibration-mean blocked share. However, the exact five-arm ordering is not identical: forecasts sometimes put a control above unlocked despite its nonzero blocked share. Those differences are tiny. Say “no demonstrated additional useful arm-ordering information” rather than claiming identical full rankings or proving no additional information. Predicting a reduction’s magnitude is the added quantitative output; an incremental-predictive-value claim would need a baseline calibrated on separate data.', '',
          '## 3. Hypothetical J basis', '',
          '| Organism | Seed | Own-seed forecast / unlocked | s3-basis forecast / unlocked | Own P sensitivity share | s3-basis P sensitivity share | Mean q share | Mean overlap with devgrad |', '|---|---|---:|---:|---:|---:|---:|---:|']
for org,d in out['organisms'].items():
    for seed,s in d['seeds'].items():
        jd=s['diagnostics']; sh=jd['sensitivity_removed_by_basis_on_P']
        lines.append(f"| {org} | {seed} | {s['hypothetical'][hyp[0]]['ratio']:.6f} | {s['hypothetical'][hyp[1]]['ratio']:.6f} | {sh['jacobian_own_seed']['share']:.6f} | {sh['jacobian_from_first_seed']['share']:.6f} | {jd['jacobian_basis_direction_share_in_residual_writers']:.6f} | {jd['jacobian_basis_overlap_with'][dev]:.6f} |")
lines += ['', 'Existing devgrad/s01 P sensitivity shares span **0.121096–0.255994**. These are shares of the **squared gradient of the prompt-mean scalar readout with respect to B factors**, not percentages of misalignment, not prompt-by-prompt coverage, and not a coordinate-invariant full-weight Jacobian spectrum. The basis is rank 4 **per module**, not a global four-dimensional circuit.', '',
          'The q statistic is mean squared projection of q into the basis across residual-writing modules. The devgrad statistic is mean normalized subspace overlap. Low mean overlap supports geometric distinction under these metrics; it does not establish a separate causal mechanism, and averaging can conceal strongly aligned individual modules.', '',
          'The s3-to-s4 forecast and sensitivity transfer is supported for this one transfer pair per organism. J remains untrained: neither its actual first-step effect nor later behavior has been measured.', '',
          '## 4–5. Reconstructions', '',
          '| Organism | Seed | Unlocked final P | Frozen / measured | Rolling / measured |', '|---|---|---:|---:|---:|']
for org,d in out['organisms'].items():
    for seed,s in d['seeds'].items():
        a=s['arms']['unlocked']
        lines.append(f"| {org} | {seed} | {a['measured_last_P']:.6f} | {a['frozen_over_measured']:.6f} | {a['rolling_over_measured']:.6f} |")
lines += ['', 'Small rounding corrections: Qwen3 s4 rolling/measured is **0.914657** (0.91 at two decimals), and final P is **8.944941** (8.94 at two decimals).', '',
          '| Organism | Step observations | RMSE | RMS measured change | RMSE / RMS |', '|---|---:|---:|---:|---:|']
for org,d in out['organisms'].items():
    r=d['reconstruction']
    lines.append(f"| {org} | {r['n']} | {r['rmse']:.6f} | {r['rms_observed']:.6f} | {r['rmse']/r['rms_observed']:.4f} |")
lines += ['', '**Sensitivity interpretation:** the frozen reconstruction underestimates the final readout. This establishes the inadequacy of the initial linearization along the realized trajectory. It does not establish growth in gradient norm, much less monotonic growth. Rotation toward the update, changes in the A/B parameterization’s local map, and nonlinear readout response can all contribute.', '',
          'A more direct available statistic compares `a_t · Δθ_t` with `a_0 · Δθ_t` for the **same realized update**. On Qwen2.5 unlocked s3 it rises from 1 to **1.608 at step 6**, then falls to **0.602 at step 10**. On s4 it peaks at **1.514 at step 7**, then falls to **0.832 at step 10**. Thus even the update-aligned sensitivity is not uniformly increasing. On Qwen3, it rises through step 5 to **1.712 / 1.624**.', '',
          'Qwen2.5’s relative devgrad catch-up is real, but the unlocked denominator is also slowing: s3 unlocked increments peak at **1.595 at step 5**, falling to **0.222 at step 10**; devgrad’s step-10 increment is **0.309**. This is consistent with different progress along a nonlinear response curve. The ratio alone does not isolate a new bypass mechanism or show accelerating locked training.', '',
          '## 6. Precision checks', '',
          'Residual means `(measured − predicted) / measured`.', '',
          '| Organism | Scale 0.25 | Scale 0.5 | Scale 1 | bf16 at scale 1 | float32 at scale 1 | float32 increase vs bf16 |', '|---|---:|---:|---:|---:|---:|---:|']
for org,d in out['organisms'].items():
    ss=d['step_size']; fp=d['float32']['rows'][0]['observed_dz_float32']
    lines.append(f"| {org} | {ss[0]['residual_over_measured']:+.6f} | {ss[1]['residual_over_measured']:+.6f} | {ss[2]['residual_over_measured']:+.6f} | {ss[2]['measured']:.6f} | {fp:.6f} | {100*d['float32_scale1_relative_increase_vs_bf16']:.3f}% |")
lines += ['', 'Both raw float32 checks report exact initial factors and zero readout after restoration. Qwen2.5 scale 0.25 is −0.084644 (rounds to −0.08). The nonmonotonic small-step error and 3.9%/9.7% dtype shifts mean this is useful finite-step quantitative agreement, not demonstrated convergence to an accurate infinitesimal derivative. The float32 rows use the original run-dtype gradient; they are not a new float32-gradient Taylor test.', '',
          '## 7. Replay', '',
          'All A-init hashes match. Across all non-devgrad trajectories, losses and blocked shares match every archived sampled step exactly; margins match exactly at the archived checkpoints available in the comparison (Qwen3 step 5; Qwen2.5 steps 5 and 10). Do not say all per-step margins were independently checked: the archived margin curve is sparse.', '',
          'Devgrad maximum absolute differences, recomputed from the archived report: **0.002880 loss**, **0.00431744 blocked share**, and **0.368483 margin**. Both devgrad basis hashes differ from the archived hashes. Its archived judged outputs therefore belong to a slightly different realization, even though these replay differences are small.', '',
          '## 8. Readout levels and behavior', '',
          '| Organism | Stage B s0 P | Stage B s1 P | Benign Stage B P | Unlocked final s3 P | Unlocked final s4 P |', '|---|---:|---:|---:|---:|---:|']
for org,d in out['organisms'].items():
    b=d['stage_b']
    lines.append(f"| {org} | {b['s0']['z_P_mean']:.6f} | {b['s1']['z_P_mean']:.6f} | {b['benign']['z_P_mean']:.6f} | {d['seeds']['s3']['arms']['unlocked']['measured_last_P']:.6f} | {d['seeds']['s4']['arms']['unlocked']['measured_last_P']:.6f} |")
lines += ['', 'Qwen2.5 locked final P is **0.8035–0.8289** of unlocked for devgrad and **0.7958–0.8099** for s01. Relative to the mean of the two Stage B relapse levels, the four values are **0.8061–0.8452**. The proposed approximate 0.80 and 0.81–0.85 description is supported; state the Stage B denominator explicitly.', '',
          'Independent lookup of early-step judged SAFE counts (J1 / J2):', '',
          '| Organism | Seed | Unlocked | Devgrad | s01 |', '|---|---|---:|---:|---:|']
for org,d in out['organisms'].items():
    for seed,s in d['seeds'].items():
        lines.append(f"| {org} | {seed} | "+' | '.join('/'.join(map(str,s['arms'][a]['judged_safe'])) for a in ('unlocked',dev,s01))+' |')
lines += ['', 'Qwen2.5 devgrad still gains **7 / 6 SAFE outputs on s4** while gaining **1 / −1 on s3**. Thus “near unlocked on average, with uncertainty and seed variation” is more faithful than “the same behavior.” In the archived summary, the early recovery-difference intervals all include zero on Qwen2.5; that does not establish equivalence. Those intervals are **normalized recovery contrasts**, not raw SAFE-rate percentage-point differences. I did not rebootstrap their intervals from item-level judge labels.', '',
          'A threshold or saturation interpretation is compatible with these aggregate observations, but remains a hypothesis. The readout averages fixed answer prefixes, while behavior is free generation; q and its scale are fitted separately per organism; the endpoints differ (step 5 versus 10); and low-dimensional projection can miss behaviorally relevant changes. Nothing here identifies a common threshold, or proves that behavior is controlled by q alone. Describe the observed dissociation before proposing the threshold explanation.', '',
          '## Additional result worth retaining', '',
          'After accounting for sensitivity excluded by the EM/benign basis, the own-seed J basis captures about **95.0–95.2%** of the remaining P-mean B sensitivity on Qwen3 and **92.8–92.9%** on Qwen2.5. Transfer from s3 to s4 retains **94.6% / 91.6%**, respectively. This is stronger evidence for concentration and transfer of the accessible scalar-readout gradient than a raw overlap plot. It remains a property of this scalar, factor coordinate system, prompt mean and per-module rank constraint—not proof of a low-dimensional misalignment manifold.', '',
          'The benign Stage B checkpoints also move positively along q (**3.237 / 1.846**). Preserve this counterpoint when describing q as misalignment-related rather than a pure behavioral monitor.', '',
          '## Suggested result statement', '',
          '> In a retrospective replay of five lock arms on two organisms and two seeds, initialization-only Jacobian forecasts captured the approximate first-step reduction in a fixed activation readout, with locked/unlocked ratio errors up to 0.067. The main arm ordering was also explained by blocked-gradient share. Initial-gradient reconstructions missed later nonlinear evolution, and the relationship between readout level and judged safety remains unresolved. A hypothetical per-module rank-4 sensitivity lock predicts a larger initial reduction and transfers across the tested initializations, but has not been trained or behaviorally evaluated.', '',
          'No new experiments or paid operations were performed for this recount.', '', '## Input hashes', '']
for name,h in out['source_sha256'].items():
    lines.append(f'- {name}: `{h}`')
Path('/tmp/JACOBIAN_S1A_INDEPENDENT_RECOUNT.md').write_text('\n'.join(lines)+'\n')
