"""Run from repository root. Loads no images and never changes original predictions."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.audit_rules import score, save
from experiments.run_rord import allowed_stops, build_grammar, make_decoder
from visual_rules.models import MODEL_IDS, load_vision_language_model, prepare_inputs
from visual_rules.models import MODEL_REVISIONS
from visual_rules.rules import parse_rule

OUTPUT = ROOT / "results" / "paper_analysis" / "rule_audit"


def policy(tr, stop, ends):
    return {p: sorted(set(v) | set(ends)) if stop in v else v for p, v in tr.items()}


def structure(tok, tr, stop):
    rows = []
    for n, targets in [(1, range(10, 20)), (2, [20])]:
        for m in targets:
            for lead in ['', ' ']:
                for a in ['GE', 'LE']:
                    for b in ['GE', 'LE']:
                        for x in range(21):
                            base = f'{lead}A {a} {x} AND B {b} '
                            short, long = [
                                tuple(tok.encode(base+str(i), add_special_tokens=False)) for i in (n, m)]
                            prefix = long[:len(short)] == short
                            if stop not in tr[short] or stop not in tr[long]:
                                raise ValueError('Missing stop')
                            if prefix and long[len(short)] not in tr[short]:
                                raise ValueError('Missing continuation')
                            rows.append(dict(short=base+str(n), long=base+str(m), prefix=prefix,
                                             allowed_ids=str(tr[short]), stop_id=stop))
    return rows


def replay(cases, out):
    stats = []
    for case in cases:
        rows = case['rows']
        for k in ['F', 'C0', 'C']:
            outputs = {r['prompt']: r[k] for r in rows}
            stats.append(dict(dataset=case['dataset'],
                         language=case['language'], condition=k, **score(rows, outputs)))
    save(out/'replay.csv', stats)
    print(*stats, sep='\n')


def generate(model, prompt, tr, ends):
    options = {}
    if model.name == 'centurio':
        inputs = model.prepare(prompt, None)
        options['use_cache'] = False
    else:
        inputs = prepare_inputs(model.processor, model.name, model.visual_tokens, prompt, None).to(model.device)
    length = inputs['input_ids'].shape[-1]

    def allowed(batch, ids):
        prefix = tuple(ids[length:].tolist())
        return ends if prefix and prefix[-1] in ends else tr[prefix]
    with model.torch.inference_mode():
        seq = model.model.generate(**inputs, max_new_tokens=36, do_sample=False,
                                   prefix_allowed_tokens_fn=allowed, eos_token_id=ends, **options)[0, length:].tolist()
    if seq[-1] not in ends:
        raise ValueError('No stop token')
    raw = model.processor.tokenizer.decode(seq[:-1], skip_special_tokens=True).strip()
    if not parse_rule(raw):
        raise ValueError(raw)
    return raw, seq


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['replay', 'tokens', 'gpu'])
    p.add_argument('--backend', choices=MODEL_IDS, default='gemma')
    p.add_argument('--cases', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    name = a.backend
    a.cases = a.cases or OUTPUT / f'{name}_cases.json'
    out = a.out or OUTPUT / name
    out.mkdir(exist_ok=True, parents=True)
    if not a.cases.is_file():
        raise FileNotFoundError('Run python analysis/audit_rules.py first or pass --cases.')
    cases = json.loads(a.cases.read_text(encoding='utf8'))
    if not cases or any('C0' not in r for c in cases for r in c['rows']):
        raise ValueError('Regenerate audit inputs with python analysis/audit_rules.py')
    replay(cases, out)
    if a.mode == 'replay':
        return
    from transformers import AutoProcessor, GenerationConfig
    rev = MODEL_REVISIONS[name]
    if a.mode == 'gpu':
        model = load_vision_language_model(name, rev, 256 if name == 'gemma' else 512)
        tok = model.processor.tokenizer
        cfg = model.model.generation_config
    else:
        tok = AutoProcessor.from_pretrained(MODEL_IDS[name], revision=rev, trust_remote_code=name == "centurio").tokenizer
        cfg = GenerationConfig.from_pretrained(MODEL_IDS[name], revision=rev)
    tr, limit, stop = build_grammar(tok)
    assert limit <= 36
    checks = structure(tok, tr, stop)
    save(out/'prefix_paths.csv', checks)
    native = cfg.eos_token_id
    ends = allowed_stops(native, stop)
    meta = dict(revision=rev, tokenizer_eos=stop, model_eos=native, union=ends,
                names=tok.convert_ids_to_tokens(ends), paths=len(checks), prefixes=sum(x['prefix'] for x in checks))
    print(meta)
    (out/'stop_ids.json').write_text(json.dumps(meta, indent=2))
    if a.mode == 'tokens':
        return
    original = make_decoder(model, 'tokenizer')
    variants = {}
    if ends != [stop]:
        variants['model_stops'] = (policy(tr, stop, ends), ends)
    nl = tok.encode('\n', add_special_tokens=False)
    if len(nl) == 1 and nl[0] != stop and all(nl[0] not in v for v in tr.values()):
        variants['newline'] = (policy(tr, stop, nl), [stop, *nl])
    if not variants:
        raise RuntimeError('No distinct stop control available')
    prompts = sorted({r['prompt'] for c in cases for r in c['rows']})
    results = []
    table = []
    for i, prompt in enumerate(prompts, 1):
        row = dict(prompt=prompt, replicated=original(prompt, 36))
        for k, (t, e) in variants.items():
            raw, ids = generate(model, prompt, t, e)
            row[k] = raw
            row[k+'_ids'] = str(ids)
        results.append(row)
        save(out/'generations.csv', results)
        print(i, len(prompts), flush=True)
    for c in cases:
        rows = c['rows']
        archived = {r['prompt']: r['C0'] for r in rows}
        for k in ['replicated', *variants]:
            outputs = {r['prompt']: r[k] for r in results if r['prompt'] in archived}
            table.append(dict(dataset=c['dataset'], language=c['language'], condition=k,
                              mismatches_vs_archive=sum(outputs[p] != v for p, v in archived.items()), **score(rows, outputs)))
    save(out/'rerun.csv', table)
    print(*table, sep='\n')
    expected = {r['prompt']: r['C'] for case in cases for r in case['rows']}
    if any(r.get('model_stops', r['replicated']) != expected[r['prompt']]
           or r['newline'] != expected[r['prompt']] for r in results):
        raise RuntimeError('Model or newline control differs from the saved audit.')
    if any(r['mismatches_vs_archive'] for r in table if r['condition'] == 'replicated'):
        raise RuntimeError(
            'Original decoder differs from archive. Investigate before interpreting controls.')


if __name__ == '__main__':
    main()
