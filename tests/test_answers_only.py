"""No-hook recording, independent sequence scores, isolation and snapshot entrypoint."""
import copy
import json

import pytest
import torch
from torch import nn

from circuitreel import Recorder, validate_run
from circuitreel.answers import answer_summary
from circuitreel.export import render_html, write_dashboard


class NoHooks(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.drop = nn.Dropout(.3)
        self.out = nn.Linear(16, 12)

    def forward(self, ids):
        return self.out(self.drop(self.emb(ids)))


def test_answers_match_independent_sequence_scores_and_preserve_training():
    torch.manual_seed(3)
    model = NoHooks()
    reference = copy.deepcopy(model)
    rng = torch.get_rng_state().clone()
    rec = Recorder(model, [[1, 2], [3, 4, 5]], [[6, 7], [8]], foils=[[9, 10], [11]],
                   every=1, answers_only=True, cost_budget=None)
    assert model.training and torch.equal(rng, torch.get_rng_state())
    for p, a, foil, o in zip(rec.prompts, rec.answers, rec.foils, rec.observations[0]):
        model.eval()
        lp = model(torch.tensor([p + a[:-1]])).log_softmax(-1)[0, len(p)-1:]
        wanted = sum(lp[j, token].item() for j, token in enumerate(a))
        flp = model(torch.tensor([p + foil[:-1]])).log_softmax(-1)[0, len(p)-1:]
        wrong = sum(flp[j, token].item() for j, token in enumerate(foil))
        assert o['baseline']['logprob'] == pytest.approx(wanted, abs=1e-5)
        assert o['baseline']['margin'] == pytest.approx(wanted-wrong, abs=1e-5)
        assert not o['effects'] and 'attention' not in o and 'null' not in o
    model.train()
    # Probe between backward and update, including a random eval hook.
    rec.eval_fn = lambda m: {'random': torch.rand(()).item()}
    initial_rng = torch.get_rng_state()
    for m in (model, reference):
        torch.set_rng_state(initial_rng)
        opt = torch.optim.Adam(m.parameters())
        loss = m(torch.tensor([[1, 2, 3]])).sum()
        loss.backward()
        if m is model:
            grads = [p.grad.clone() for p in m.parameters()]
            rec.after_step(1)
            assert all(torch.equal(g, p.grad) for g,p in zip(grads,m.parameters()))
        opt.step()
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),reference.parameters()))
    record = rec.to_dict()
    validate_run(record)
    assert record['probe']['heads'] == [] and record['interventions']['list'] == []
    assert 'Probe answers by group' in render_html(record)
    forged = copy.deepcopy(record)
    forged['observations'][0]['null'] = [{'logprob': -1, 'margin': 0}]
    with pytest.raises(ValueError, match='answers_only'):
        validate_run(forged)
    broken = copy.deepcopy(record)
    broken['probe'].pop('measurement')
    with pytest.raises(ValueError):
        validate_run(broken)


def test_answers_only_exception_restores_mode_and_rng():
    m = NoHooks()
    rec = Recorder(m, [[1]], [2], every=1, answers_only=True, capture_initial=False)
    assert rec.to_dict()['answer_summary']['rows'] == []
    def fail(model):
        torch.rand(3)
        raise RuntimeError('failure')
    rec.eval_fn = fail
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match='failure'):
        rec.probe(0)
    assert m.training and torch.equal(rng, torch.get_rng_state())
    assert rec.observations == {}
    with pytest.raises(ValueError, match='answers_only'):
        Recorder(m, [[1]], [2], every=1, answers_only=True, base_context=lambda: None)


def test_retention_uses_fixed_initial_cohort_and_missing_is_not_zero():
    run = {'steps': [0, 1, 2], 'prompts': [dict(id=f'p{i}', target_id=1, label='fact: x') for i in range(3)],
           'observations': []}
    for step, values in enumerate([[True, True, False], [True, False, True], [True, None, True]]):
        for i, correct in enumerate(values):
            if correct is not None:
                run['observations'].append(dict(step=step, prompt=f'p{i}', baseline=dict(top_id=int(correct), p_target=.5)))
    rows = answer_summary(run)['rows']
    assert [r['accuracy'] for r in rows] == [2/3, 2/3, 1]
    assert [r['retention'] for r in rows] == [1, .5, None]
    assert rows[-1]['n'] == 2 and rows[-1]['total'] == 3


def test_answers_only_cli_snapshots(tmp_path, monkeypatch):
    pytest.importorskip('safetensors')
    from test_offline import tiny_spool, write_probes
    from circuitreel.cli import main
    import circuitreel.offline as offline
    run = tiny_spool(tmp_path)
    def fail(*args):
        raise AssertionError('answers-only must not attach intervention adapters')
    monkeypatch.setattr(offline, '_attach', fail)
    probes = write_probes(tmp_path/'probes.jsonl', [
        {'ids':[1,2], 'target_ids':[3,4], 'foil_ids':[5,6], 'group':'taught'},
        {'ids':[1,2,3,4], 'target_id':0, 'group':'stop'},
        {'ids':[5,6], 'target_id':7, 'group':'fact'}])
    assert main(['probe', str(run), '--answers-only', '--probes', str(probes),
                 '--model', 'test_offline:tiny', '--no-capabilities']) == 0
    record = json.loads((run/'run.json').read_text())
    validate_run(record)
    assert record['steps'] == [0,2,4,6]
    summary = json.loads((run/'answers.json').read_text())
    assert {r['group'] for r in summary['rows']} == {'taught','stop','fact'}
    assert len(summary['rows']) == 12


def test_answers_dashboard_browser(tmp_path):
    pw = pytest.importorskip('playwright.sync_api')
    rec = Recorder(NoHooks(), [[1,2],[2,3]], [[3,4],[4]], every=1, answers_only=True,
                   prompt_labels=['taught: x','stop: y'])
    rec.probe(1)
    path = write_dashboard(rec.to_dict(), tmp_path/'answers.html')
    errors = []
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(path.as_uri())
        assert page.locator('#answers-panel').is_visible()
        assert page.locator('#answers-groups tbody tr').count() == 4
        assert page.locator('#answers-groups svg').count() == 2
        assert not page.locator('#importance-zero').is_visible()
        assert not errors
        browser.close()


def test_sparse_historical_answers_remain_exportable():
    from circuitreel.export import render_dashboard
    from tiny_model import Tiny
    run = Recorder(Tiny(), [[1,2], [2,3], [3,4]], [3,4,5], every=1).to_dict()
    run['observations'][0].pop('baseline')
    run['observations'][1]['baseline'] = None
    # A valid sequence correctness can exist without a recorded first-token top prediction.
    run['observations'][2]['baseline'] = {'correct': True, 'p_target': None}
    validate_run(run)
    summary = answer_summary(run)
    assert summary['rows'][0]['accuracy'] == 1
    assert summary['rows'][0]['accuracy_n'] == 1
    assert summary['rows'][0]['p_target'] is None
    assert 'Probe answers by group' in render_dashboard(run)


def test_legacy_null_target_ids_preserve_known_correctness():
    from tiny_model import Tiny
    from circuitreel.export import render_dashboard
    run = Recorder(Tiny(), [[1,2]], [3], every=1).to_dict()
    run['prompts'][0]['target_ids'] = None
    run['observations'][0]['baseline']['top_id'] = 3
    validate_run(run)
    assert answer_summary(run)['rows'][0]['accuracy'] == 1
    assert 'Probe answers by group' in render_dashboard(run)
