"""The scorer enforces the protocol's manipulation check before its help/hurt bar."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('blind', Path(__file__).parents[1]/'scripts/planted_fault/blind.py')
blind = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blind)


@pytest.mark.parametrize('clean_accuracy, verdict', [(.79, 'void: clean accuracy below 0.80'),
                                                     (.95, 'arm A is no better')])
def test_manipulation_check_excludes_ineffective_masked_runs(tmp_path, monkeypatch, clean_accuracy, verdict):
    monkeypatch.setattr(blind, 'S', tmp_path)
    jobs = []
    for condition, count in blind.SEEDS.items():
        for seed in range(count):
            code = f'{condition}{seed}'
            jobs.append(f'{code} {condition} {seed} 0')
            raw = tmp_path/'raw'/code
            raw.mkdir(parents=True)
            (raw/'train.json').write_text(json.dumps({'accuracy': clean_accuracy if condition in ('clean','masked_labels') else 0,
                                                     'stop_rate': 0 if condition == 'missing_eos' else 1}))
            (tmp_path/'verdicts').mkdir(exist_ok=True)
            for arm in 'AB':
                (tmp_path/'verdicts'/f'{code}.{arm}.json').write_text(json.dumps({
                    'fault': condition != 'clean', 'primary': blind.LABEL.get(condition,'none')}))
    (tmp_path/'jobs.txt').write_text('\n'.join(jobs))
    blind.score()
    score = json.loads((tmp_path/'score.json').read_text())
    assert score['verdict'] == verdict
    assert score['counted_faulty_runs'] == 12
    assert score['not_taken'] == [f'masked_labels{i}' for i in range(3)]
    assert score['A']['correct'] == score['B']['correct'] == 12
    assert score['A']['per_fault']['masked_labels'] == [0,0]
