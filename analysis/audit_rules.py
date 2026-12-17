"""Run from the visual-rule-grounding repository root."""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.analyze_results import find_runs, read_run
from analysis.paper_inputs import controls, paper_runs
from visual_rules.methods import run_method
from visual_rules.models import MODEL_REVISIONS
from visual_rules.rules import parse_values, parse_rule

OUTPUT = ROOT / "results" / "paper_analysis" / "rule_audit"


def prompt(e):
    calls = []
    run_method('execute', e, lambda p, i, n, g: calls.append((p, n)) or g)
    assert calls[1][1] == 36
    return calls[1][0]


def key(rule):
    return sorted((c.feature, c.comparison, c.threshold) for c in rule.clauses) if rule else []


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def classify(raw):
    if parse_rule(raw):
        return 'parsed'
    if re.search(r'\bOR\b', raw, re.I):
        return 'OR with GAP call' if re.search(r'\bGAP\s*\(', raw, re.I) else 'OR without GAP call'
    return 'other invalid'


def score(rows, outputs):
    pairs = defaultdict(list)
    exact = valid = 0
    for r in rows:
        rule = parse_rule(outputs[r['prompt']])
        counts = parse_values(r['counts'])
        ans = rule.applies(counts) if rule and counts else None
        valid += int(bool(rule))
        exact += int(key(rule) == key(parse_rule(r['ref'])))
        pairs[r['group']].append(ans is r['gold'])
    assert all(len(v) == 4 for v in pairs.values())
    return dict(items=len(rows), prompts=len(outputs), parsed=valid, exact=exact,
                exact_pct=round(100*exact/len(rows), 2), pairs=len(pairs),
                all_four_pct=round(100*sum(map(all, pairs.values()))/len(pairs), 2))


def thresholds(rule):
    parsed = parse_rule(rule)
    if not parsed:
        return {}
    return {k: v[0] for k in 'AB' if len(v := [c.threshold for c in parsed.clauses if c.feature == k]) == 1}


def audit(root, out):
    out.mkdir(exist_ok=True, parents=True)
    data = defaultdict(list)
    seen = {}
    audits = controls()
    inputs = paper_runs(audits) if root is None else (
        read_run(d, s, z) for d, s, z in find_runs(root) if d in ('rord', 'heldout')
    )
    for a in inputs:
        d, m = a['dataset'], a['model']
        if d == 'scenediff':
            continue
        assert a['config']['model_revision'] == MODEL_REVISIONS[m]
        if seen.setdefault(d, a['fingerprint']) != a['fingerprint']:
            raise ValueError('Mismatched datasets')
        idx = {(p['id'], p['method']): p for p in a['predictions']}
        for i, e in a['examples'].items():
            f, c = [idx[i, k]['raw'] for k in ('execute', 'constrained')]
            assert f['values'] == c['values']
            for method, raw in [('execute', f), ('constrained', c)]:
                rule = parse_rule(raw['rule'])
                counts = parse_values(raw['values'])
                assert (rule.applies(counts) if rule and counts else None) is idx[i, method]['answer']
            text = prompt(e)
            archived = audits[m]['rules'][text]
            policy = 'C' if a['config'].get('stop_policy') == 'model' else 'C0'
            if archived[policy] != c['rule']:
                raise ValueError(f'Unexpected {policy} output for {m} on {i}')
            data[d, m, e['language']].append(dict(group=e['group'], prompt=text,
                                                  ref=e['rule_code'], gold=e['answer'], counts=f['values'], F=f['rule'], C0=archived['C0'], C=archived['C']))
    if not data:
        raise ValueError('No matching archives. Check --results.')
    stats = []
    hist = []
    raw = []
    cases = defaultdict(list)
    for (d, m, l), rows in sorted(data.items()):
        if len(rows) != {'rord': 692, 'heldout': 96}[d]:
            raise ValueError('Duplicate or incomplete archives')
        cases[m].append(dict(dataset=d, language=l, rows=rows))
        freq = Counter(r['prompt'] for r in rows)
        unique = {r['prompt']: r for r in rows}
        for p, r in unique.items():
            assert all((v['F'], v['C'], v['ref']) == (r['F'], r['C'], r['ref'])
                       for v in rows if v['prompt'] == p)
            raw.append(dict(dataset=d, model=m, language=l, items=freq[p], reference=r['ref'],
                            free=r['F'], tokenizer_only=r['C0'], constrained=r['C'], free_category=classify(r['F']), prompt=p))
        for k in ['F', 'C0', 'C']:
            stats.append(dict(dataset=d, model=m, language=l, method=k, **
                         score(rows, {p: r[k] for p, r in unique.items()})))
            for unit, subset in [('items', rows), ('prompts', list(unique.values()))]:
                for axis in 'AB':
                    changes = Counter((thresholds(r['ref'])[axis], thresholds(
                        r[k]).get(axis, 'missing')) for r in subset)
                    for (gold, pred), n in changes.items():
                        hist.append(dict(dataset=d, model=m, language=l, method=k, unit=unit,
                                    feature=axis, reference=gold, prediction=pred, n=n))
    save(out/'summary.csv', stats)
    save(out/'raw_rules.csv', raw)
    save(out/'thresholds.csv', hist)
    q = []
    for d in sorted(seen):
        rows = [r for r in raw if r['dataset'] == d and r['model'] == 'qwen' and r['language'] == 'bn']
        for k in sorted(set(r['free_category'] for r in rows)):
            sub = [r for r in rows if r['free_category'] == k]
            q.append(dict(dataset=d, category=k, prompts=len(sub), items=sum(r['items'] for r in sub)))
    if q:
        save(out/'qwen_bn.csv', q)
    for model, records in cases.items():
        (out/f'{model}_cases.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf8')
    print(*q, sep='\n')
    print('Saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path)
    ap.add_argument('--out', type=Path, default=OUTPUT)
    a = ap.parse_args()
    audit(a.results, a.out)
