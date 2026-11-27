"""Compare two existing batches without treating matching seeds as new evidence.

python scripts/planted_fault/provenance.py --first ~/.cr-pf/raw --second ~/.cr-pf-sky/raw --jobs ~/.cr-pf/jobs.txt --out reports/planted-fault/provenance.json
"""
import argparse
import json
from pathlib import Path

from analyze import sha256


def compare(first, second, jobs):
    rows = []
    for line in jobs.read_text().splitlines():
        code, condition, seed, mlp = line.split()
        row = {'code': code, 'condition': condition, 'seed': int(seed),
               'second_JOB_OK': (second / code / 'JOB_OK').exists(), 'files': {}}
        for name in ['run.json', 'train.json'] + (['mlp/run.json'] if mlp == '1' else []):
            a, b = first / code / name, second / code / name
            x, y = json.loads(a.read_text()), json.loads(b.read_text())
            fields = ['observations', 'prompts', 'steps'] if name.endswith('run.json') else ['task', 'general', 'accuracy', 'stop_rate']
            row['files'][name] = {'first_sha256': sha256(a), 'second_sha256': sha256(b),
                                 'equal_fields': {k: x[k] == y[k] for k in fields}}
        rows.append(row)
    return {'first': str(first), 'second': str(second), 'rows': rows,
            'note': 'Same seed identities. Matching measured fields do not add independent seed evidence; byte hashes include metadata.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('first', 'second', 'jobs', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(compare(args.first, args.second, args.jobs), indent=1) + '\n')
