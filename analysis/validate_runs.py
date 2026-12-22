"""Validate completeness of the two recorded inference runs without loading models."""
from pathlib import Path
import json
import math
import hashlib

ROOT = Path(__file__).resolve().parents[1]
KEY = ('model', 'dataset', 'id', 'kind', 'severity', 'repeat', 'method')
DATASETS = {'exchange_rate', 'monash_weather', 'ercot', 'monash_nn5_weekly', 'monash_tourism_monthly'}
HIGH = [('clean', 0.), ('outlier', .05), ('noise', 1.), ('missing', .3), ('block', .3)]
LOW = [('outlier', .01), ('noise', .25), ('missing', .1), ('block', .1)]

def validate(name, models, methods, limit, repeats, pilot, count):
    folder = ROOT / 'results' / name
    cfg = json.loads((folder / 'manifest.json').read_text())
    assert set(cfg['datasets']) == DATASETS
    expected_cfg = dict(models=models, methods=methods, limit=limit, repeats=repeats,
                        pilot=pilot, toy=False, samples=40, contexts=4, batch=2,
                        context_length=512, device='cuda')
    for key, value in expected_cfg.items():
        assert cfg[key] == value, (name, key, cfg[key], value)
    raw = (folder / 'cases.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    keys = {tuple(r[k] for k in KEY) for r in rows}
    assert len(rows) == len(keys) == count
    ids = {ds: {r['id'] for r in rows if r['dataset'] == ds} for ds in DATASETS}
    assert all(len(v) == limit for v in ids.values())
    scenarios = HIGH if pilot else HIGH + LOW
    expected = {(m, ds, i, k, s, rep, method)
                for m in models for ds in DATASETS for i in ids[ds]
                for k, s in scenarios for rep in range(1 if k=='clean' else repeats)
                for method in methods}
    assert keys == expected
    for r in rows:
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, (int, float)))
        assert 0 <= r['coverage80'] <= 1 and r['CRPS'] >= 0 and r['seconds'] > 0
        assert r['MASE'] >= 0
    print(f"{name}: {count:,} complete unique evaluations; "
          f"{sum(r['seconds'] for r in rows)/60:.2f} summed evaluation minutes")
    print("  SHA256:", hashlib.sha256(raw).hexdigest())

if __name__ == '__main__':
    validate('main_public', ['public'], ['raw','linear','impute','smooth'], 8, 2, False, 2720)
    validate('ablation', ['public','real','mixed','synthetic'], ['raw','impute','smooth'], 4, 1, True, 1200)
