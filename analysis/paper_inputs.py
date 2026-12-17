import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from visual_rules.methods import run_method
from visual_rules.models import MODEL_REVISIONS
from visual_rules.rules import parse_decision, parse_rule

INPUTS = Path(__file__).resolve().parents[1] / 'data' / 'paper_inputs.zip'


def controls():
    with ZipFile(INPUTS) as archive:
        audits = json.loads(archive.read('termination.json'))
        if set(audits) != {'gemma', 'qwen', 'centurio', 'smolvlm'}:
            raise ValueError('Incomplete model coverage')
        for model, audit in audits.items():
            paths = list(csv.DictReader(archive.read(f'prefixes/{model}.csv').decode('utf-8-sig').splitlines()))
            if len(paths) != 1848 or any(row['prefix'] != 'True' for row in paths):
                raise ValueError(f'Invalid prefix paths for {model}')
            audit['prefix_paths'] = len(paths)
    for model, audit in audits.items():
        if audit['revision'] != MODEL_REVISIONS[model] or len(audit['rules']) != 86:
            raise ValueError(f'Incomplete or mismatched audit for {model}')
        native = audit['model_eos']
        stops = {audit['tokenizer_eos'], *([native] if isinstance(native, int) else native or [])}
        for rule in audit['rules'].values():
            if rule['stop'] not in stops or rule['C'] != rule['newline'] or not parse_rule(rule['C']):
                raise ValueError(f'Inconsistent termination control for {model}')
    return audits


def termination_summary(audits):
    for model, audit in audits.items():
        rules = audit['rules'].values()
        changes = Counter()
        for r in rules:
            if r['C0'] != r['C']:
                old, new = r['C0'].split(), r['C'].split()
                if old[:-1] != new[:-1]:
                    raise ValueError('Unexpected change outside the final threshold')
                changes[old[-1] + ' to ' + new[-1]] += 1
        yield dict(model=model, prompts=len(rules), prefix_paths=audit["prefix_paths"], tokenizer_eos=audit['tokenizer_eos'],
                   model_eos=audit['model_eos'], changed=sum(changes.values()),
                   thresholds=dict(changes), final_tokens=dict(Counter(r['stop'] for r in rules)),
                   newline_matches=sum(r['C'] == r['newline'] for r in rules))


def execute(example, counts, lookup):
    return run_method('execute', example, lambda p, image, n, ref: counts if image else lookup(p))


def apply_audit(run, audit):
    if run['config']['model_revision'] != audit['revision']:
        raise ValueError('Audit checkpoint mismatch')
    for row in run['predictions']:
        if row['method'] != 'constrained':
            continue
        def lookup(prompt):
            result = audit['rules'][prompt]
            if row['raw']['rule'] != result['C0']:
                raise ValueError(f"Original output differs from audit for {row['id']}")
            return result['C']
        row.update(execute(run['examples'][row['id']], row['raw']['values'], lookup))
    run['predictions_sha256'] = sha256(json.dumps(run['predictions'], sort_keys=True).encode()).hexdigest()


def paper_runs(audits):
    with ZipFile(INPUTS) as archive:
        for dataset in ('rord', 'heldout', 'scenediff'):
            manifest = archive.read(dataset + '/manifest.json')
            digest = sha256(manifest).hexdigest()
            raw = archive.read(dataset + '/examples.jsonl')
            if sha256(raw).hexdigest() != json.loads(manifest)['examples_sha256']:
                raise ValueError(f'Example mismatch for {dataset}')
            examples = {e['id']: e for e in map(json.loads, raw.splitlines())}
            clusters = json.loads(archive.read(dataset + '/clusters.json'))
            for model in (['qwen'] if dataset == 'scenediff' else audits):
                source = f'{dataset}/{model}.json'
                record = json.loads(archive.read(source))
                if record['config']['dataset_sha256'] != digest or set(record['direct']) != set(examples):
                    raise ValueError(f'Input mismatch for {source}')
                predictions = []
                for i, e in examples.items():
                    meta = dict(id=i, group=e['group'], language=e['language'], condition=e['condition'],
                                cluster=clusters[e['group']], gold=e['answer'])
                    direct = record['direct'][i]
                    predictions.append(dict(**meta, method='direct', answer=parse_decision(direct),
                                            raw={'decision': direct}))
                    counts = record['counts'][e['image']]
                    free = execute(e, counts, record['free'].__getitem__)
                    original = execute(e, counts, lambda p: audits[model]['rules'][p]['C0'])
                    predictions.append(dict(**meta, method='execute', **free))
                    predictions.append(dict(**meta, method='constrained', **original))
                yield dict(dataset=dataset, model=model, source=INPUTS.name + '!' + source,
                           fingerprint=digest, examples=examples, clusters=clusters,
                           predictions=predictions, config=record['config'], compute=record['compute'],
                           predictions_sha256=sha256(json.dumps(predictions, sort_keys=True).encode()).hexdigest())


def ablations(run, seed, repeats):
    model = run['model']
    with ZipFile(INPUTS) as archive:
        partial = json.loads(archive.read(f'ablations/{model}.json'))
    rng = np.random.default_rng(seed)
    for language in ('en', 'bn'):
        rows = [r for r in run['predictions'] if r['language'] == language and r['method'] == 'direct']
        groups = sorted({r['cluster'] for r in rows})
        draws = rng.integers(0, len(groups), (repeats, len(groups)))
        for method, answers in partial.items():
            deltas = defaultdict(list)
            common = []
            valid = correct = 0
            for r in rows:
                answer = parse_decision(answers[r['id']])
                valid += answer is not None
                correct += answer == r['gold']
                delta = int(r['answer'] == r['gold']) - int(answer == r['gold'])
                deltas[r['cluster']].append(delta)
                if answer is not None and r['answer'] is not None:
                    common.append(delta)
            paired = np.array([np.mean(deltas[group]) for group in groups])
            lo, hi = np.percentile(paired[draws].mean(axis=1), [2.5, 97.5])
            yield dict(model=model, language=language, method=method,
                       full_accuracy=sum(r['answer'] == r['gold'] for r in rows)/len(rows),
                       full_valid=sum(r['answer'] is not None for r in rows)/len(rows),
                       accuracy=correct/len(rows), valid=valid/len(rows), difference=paired.mean(),
                       ci_low=lo, ci_high=hi, common_items=len(common), common_difference=np.mean(common))
