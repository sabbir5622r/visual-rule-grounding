EXPECTED_DATASET = "88c3ca953d50ed1ac3289106fe682e9f237dc1f122a8d82162d4ec097340e036"


from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from itertools import product
import json
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visual_rules import runner
from visual_rules.analysis import summarize_groups
from visual_rules.dataset import load_dataset
from visual_rules.methods import run_method
from visual_rules.models import CenturioModel, MODEL_IDS, MODEL_REVISIONS, load_vision_language_model
from visual_rules.rules import parse_rule


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, message):
        self.terminal.write(message)
        return self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def save_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def run_logged(directory, phase, settings, action):
    import torch

    folder = directory / phase / uuid4().hex[:12]
    folder.mkdir(parents=True)
    packages = ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "timm", "tokenizers",
                "huggingface-hub", "Pillow")
    available = {item.metadata["Name"].lower() for item in metadata.distributions()}
    record = {
        **settings, "stage": phase, "started_utc": utc_now(), "status": "started",
        "python": platform.python_version(), "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3),
        "gpu_inventory": subprocess.check_output(["nvidia-smi", "-L"], text=True).strip(),
        "software": {name: metadata.version(name) for name in packages if name.lower() in available},
    }
    path = folder / "attempt.json"
    save_json(path, record)
    gpu_count = 2 if settings["backend"] == "gemma" else 1
    for index in range(gpu_count):
        torch.cuda.reset_peak_memory_stats(index)
    started = time.monotonic()
    try:
        with (folder / "run.log").open("w", encoding="utf-8", buffering=1) as file:
            with redirect_stdout(Tee(sys.stdout, file)):
                details = action(file.name)
        record.update(details, status="finished")
        return details
    except BaseException as error:
        record.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        elapsed = time.monotonic() - started
        record.update(finished_utc=utc_now(), wall_seconds=round(elapsed, 3), gpu_count=gpu_count,
                      gpu_hours=round(elapsed * gpu_count / 3600, 6),
                      peak_allocated_gib=round(max(torch.cuda.max_memory_allocated(i) for i in range(gpu_count)) / 1024**3, 3),
                      peak_reserved_gib=round(max(torch.cuda.max_memory_reserved(i) for i in range(gpu_count)) / 1024**3, 3))
        save_json(path, record)
        print(f"Compute record: {path}", flush=True)

def export_checkpoint(state, backend):
    destination = state.parent / f"{state.name}-{backend}-results.zip"
    temporary = destination.with_suffix(".tmp")
    provenance = state / "provenance"
    roots = (state / "data", state / "runs" / backend, state / "constrained" / backend, provenance / backend)
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for file in sorted(provenance.iterdir()):
            if file.is_file():
                archive.write(file, file.relative_to(state.parent))
        for root in roots:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(state.parent))
    temporary.replace(destination)
    print(f"Download from Kaggle Output: {destination}", flush=True)

def run_baselines(state, settings, examples, load_model):
    from record_run import read_summary

    backend = settings["backend"]
    output = state / "runs" / backend
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.jsonl"

    def load_predictions():
        if not prediction_path.exists():
            return []
        return [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]

    def run_phase(log_path, limit):
        args = Namespace(
            backend=backend, revision=settings["model_revision"], data=state / "data", output=output,
            languages=("en", "bn"), methods=("direct", "execute"), take=None, max_new=limit,
            seconds=None, visual_tokens=settings["visual_tokens"], log_every=32,
        )
        runner.run_backend(args)
        sys.stdout.flush()
        return {"runner_summary": read_summary(Path(log_path))}

    runner.VisionLanguageModel = load_model
    expected = len(examples) * 2
    try:
        predictions = load_predictions()
        if len(predictions) < 32:
            run_logged(output / "compute", "smoke", settings,
                       lambda log: run_phase(log, 32 - len(predictions)))
            predictions = load_predictions()
        for language in ("en", "bn"):
            for method, key in (("direct", "decision"), ("execute", "rule")):
                trial = [row for row in predictions if row["language"] == language and row["method"] == method]
                if not trial or not any(row["raw"][key].strip() for row in trial):
                    raise RuntimeError(f"Smoke run found no nonempty {method} outputs for {language}.")
        print(f"Smoke check passed: {len(predictions)}/{expected}", flush=True)
        while len(predictions) < expected:
            before = len(predictions)
            run_logged(output / "compute", "baseline", settings, lambda log: run_phase(log, 512))
            predictions = load_predictions()
            if len(predictions) <= before:
                raise RuntimeError("The baseline stopped without saving predictions.")
            if len(predictions) < expected:
                export_checkpoint(state, backend)
        keys = {(row["method"], row["id"]) for row in predictions}
        if len(predictions) != expected or keys != {
            (method, row["id"]) for method in ("direct", "execute") for row in examples
        }:
            raise RuntimeError("Baseline predictions are incomplete.")
        return predictions
    finally:
        export_checkpoint(state, backend)

def constrained_rules(state, settings, examples, predictions, load_model):
    backend = settings["backend"]
    results_dir = state / "constrained" / backend
    results_dir.mkdir(parents=True, exist_ok=True)
    baseline = {row["id"]: row for row in predictions if row["method"] == "execute"}

    def replay(row, rule_response):
        def respond(prompt, image, token_limit, reference):
            if image is not None:
                return baseline[row["id"]]["raw"]["values"]
            return rule_response(prompt, token_limit)

        return run_method("execute", row, respond)

    requests = {}
    for row in examples:
        reference = parse_rule(row["rule_code"])
        if tuple(clause.feature for clause in reference.clauses) != ("A", "B") or any(
            not 0 <= clause.threshold <= 20 for clause in reference.clauses
        ):
            raise RuntimeError(f"The frozen grammar does not cover {row['id']}.")

        def collect(prompt, token_limit):
            requests[prompt] = token_limit
            return baseline[row["id"]]["raw"]["rule"]

        original = replay(row, collect)
        if any(original[key] != baseline[row["id"]][key]
               for key in ("answer", "rule_exact", "rule_parse_valid", "value_exact")):
            raise RuntimeError("The prior execution result could not be replayed.")

    plan = {**settings, "grammar": "A [GE|LE] [0..20] AND B [GE|LE] [0..20]", "unique_prompts": len(requests)}
    plan_path = results_dir / "settings.json"
    if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Constrained cache belongs to a different experiment.")
    save_json(plan_path, plan)
    from contextlib import closing

    with closing(sqlite3.connect(results_dir / "rules.sqlite")) as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS responses (prompt TEXT PRIMARY KEY, rule TEXT NOT NULL)")
        responses = dict(cache.execute("SELECT prompt, rule FROM responses"))
        pending = [prompt for prompt in requests if prompt not in responses]

        def decode_pending(log_path):
            model = load_model(backend, settings["model_revision"], settings["visual_tokens"])
            decode = make_decoder(model, settings["stop_policy"])
            for index, prompt in enumerate(pending, 1):
                response = decode(prompt, requests[prompt])
                if parse_rule(response) is None:
                    raise RuntimeError(f"The decoder returned an invalid rule at request {index}.")
                with cache:
                    cache.execute("INSERT INTO responses VALUES (?, ?)", (prompt, response))
                responses[prompt] = response
                if index == 1 or index % 10 == 0 or index == len(pending):
                    print(f"{len(responses)}/{len(requests)} constrained text-only rule prompts", flush=True)
            return {"text_only_calls": len(pending), "image_text_calls": 0,
                    "text_only_cache_hits": len(requests) - len(pending)}

        try:
            if pending:
                run_logged(results_dir / "compute", "constrained", settings, decode_pending)
        finally:
            export_checkpoint(state, backend)
    return results_dir, replay, responses

def main():
    parser = ArgumentParser()
    parser.add_argument("--backend", choices=("qwen", "gemma", "centurio", "smolvlm"), required=True)
    parser.add_argument("--stop-policy", choices=("model", "tokenizer"), default="model")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--compute-provider", default="unspecified")
    parser.add_argument("--usd-cost", type=float)
    args = parser.parse_args()
    state, backend = args.state, args.backend
    examples, manifest, dataset_digest = load_dataset(state / "data")
    with ZipFile(ROOT / "data" / "paper_inputs.zip") as bundle:
        accepted = {EXPECTED_DATASET, *(sha256(bundle.read(f"{name}/manifest.json")).hexdigest()
                                        for name in ("heldout", "scenediff"))}
    if dataset_digest not in accepted:
        raise RuntimeError("Use a sealed RORD, held-out or SceneDiff dataset.")
    provenance = state / "provenance"
    pairs = json.loads((provenance / "sources.json").read_text(encoding="utf-8"))["pairs"]
    by_scene = {f"photo-{pair['id']}": pair["cluster"] for pair in pairs}
    if set(by_scene) != {row["group"] for row in examples}:
        raise RuntimeError("The photo environment labels do not match the dataset.")
    settings = {
        "stop_policy": args.stop_policy,
        "backend": backend, "model_id": MODEL_IDS[backend], "model_revision": MODEL_REVISIONS[backend],
        "evaluation_batch_size": 512, "usd_cost": args.usd_cost, "compute_provider": args.compute_provider,
        "dataset_sha256": dataset_digest,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                               cwd=ROOT, text=True).strip(),
        "engine_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "transformers_version": metadata.version("transformers"),
        "resolution_policy": {
            "qwen": "512 maximum visual tokens",
            "gemma": "256 visual tokens with pan-and-scan disabled",
            "centurio": "Native 384 px tiles with tiling=2",
            "smolvlm": "634 px input resize with image splitting disabled",
        }[backend],
        "visual_tokens": 256 if backend == "gemma" else 512,
        "precision": {"centurio": "4-bit NF4 language, FP16 compute", "gemma": "FP32"}.get(backend, "FP16"),
    }
    provenance_dir = provenance / backend
    provenance_dir.mkdir(exist_ok=True)
    settings_path = provenance_dir / "configuration.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise RuntimeError("Resume with the same notebook, precision, and model revision.")
    save_json(settings_path, settings)
    shutil.copyfile(__file__, provenance_dir / "engine.py")

    model = None

    def load_model(name, revision, visual_tokens):
        nonlocal model
        if model is None:
            model = load_vision_language_model(name, revision, visual_tokens)
        return model

    predictions = run_baselines(state, settings, examples, load_model)
    results_dir, replay, responses = constrained_rules(state, settings, examples, predictions, load_model)
    evaluate(state, backend, results_dir, examples, predictions, by_scene, replay, responses)
    compute = [
        json.loads(path.read_text(encoding="utf-8"))
        for directory in (state / "runs" / backend / "compute", results_dir / "compute")
        for path in directory.rglob("attempt.json")
    ]
    completed_records = [record for record in compute if "gpu_hours" in record]
    summary = {
        "baseline_evaluations": len(predictions), "constrained_prompts": len(responses),
        "logged_attempts": len(compute), "timed_attempts": len(completed_records),
        "gpu_hours": round(sum(record["gpu_hours"] for record in completed_records), 6),
        "timed_wall_seconds": round(sum(record["wall_seconds"] for record in completed_records), 3),
        "peak_reserved_gib": max((record["peak_reserved_gib"] for record in completed_records), default=None),
        "baseline_calls": {key: sum(row.get(key, 0) for row in predictions)
                           for key in ("image_text_calls", "text_only_calls",
                                       "image_text_cache_hits", "text_only_cache_hits")},
        "usd_cost": settings["usd_cost"],
        "peak_allocated_gib": max((record["peak_allocated_gib"] for record in completed_records), default=None),
    }
    save_json(results_dir / "compute_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    export_checkpoint(state, backend)


threshold_max = 20

def build_grammar(tokenizer):
    stop = tokenizer.eos_token_id
    if stop is None:
        raise RuntimeError("The tokenizer needs an end-of-sequence token.")
    transitions = {}
    longest = 0
    for op_a, number_a, op_b, number_b in product(
        ("GE", "LE"), range(threshold_max + 1),
        ("GE", "LE"), range(threshold_max + 1),
    ):
        rule = f"A {op_a} {number_a} AND B {op_b} {number_b}"
        for candidate in (rule, " " + rule):
            tokens = tokenizer.encode(candidate, add_special_tokens=False) + [stop]
            longest = max(longest, len(tokens))
            for length, token in enumerate(tokens):
                transitions.setdefault(tuple(tokens[:length]), set()).add(token)
    return {prefix: sorted(next_tokens) for prefix, next_tokens in transitions.items()}, longest, stop

def allowed_stops(model_eos, tokenizer_eos):
    native = [model_eos] if isinstance(model_eos, int) else model_eos or []
    return sorted({tokenizer_eos, *native})


def make_decoder(model, stop_policy="model"):
    tokenizer = model.processor.tokenizer
    transitions, limit, stop = build_grammar(tokenizer)

    ends = [stop]
    if stop_policy == "model":
        ends = allowed_stops(model.model.generation_config.eos_token_id, stop)
        for prefix, tokens in transitions.items():
            if stop in tokens:
                transitions[prefix] = sorted(set(tokens).union(ends))
    elif stop_policy != "tokenizer":
        raise ValueError("Unknown stop policy")

    def decode(prompt, original_limit):
        if limit > original_limit:
            raise RuntimeError("The grammar exceeds the original rule token budget.")
        if isinstance(model, CenturioModel):
            inputs = model.prepare(prompt, None)
            generation_settings = {"use_cache": False}
        else:
            from visual_rules.models import prepare_inputs

            inputs = prepare_inputs(model.processor, model.name, model.visual_tokens, prompt, None).to(model.device)
            generation_settings = {}
        prompt_length = inputs["input_ids"].shape[-1]

        def allowed_tokens(batch_index, input_ids):
            prefix = tuple(input_ids[prompt_length:].tolist())
            if prefix and prefix[-1] in ends:
                return ends
            if prefix not in transitions:
                raise RuntimeError("Decoding left the supported rule grammar.")
            return transitions[prefix]

        with model.torch.inference_mode():
            result = model.model.generate(
                **inputs, max_new_tokens=original_limit, do_sample=False,
                prefix_allowed_tokens_fn=allowed_tokens, eos_token_id=ends, **generation_settings,
            )
        return tokenizer.batch_decode(
            result[:, prompt_length:], skip_special_tokens=True
        )[0].strip()

    return decode

def evaluate(state, backend, results_dir, examples, predictions, by_scene, replay, responses):
    baseline = {row["id"]: row for row in predictions if row["method"] == "execute"}
    import csv
    import random
    from collections import defaultdict
    from statistics import fmean

    records = [{**row, "cluster": by_scene[row["group"]]} for row in predictions]
    for row in examples:
        result = replay(row, lambda prompt, token_limit: responses[prompt])
        if not result["rule_parse_valid"]:
            raise RuntimeError(f"Invalid constrained rule for {row['id']}.")
        selected = {key: baseline[row["id"]][key] for key in ("id", "group", "condition", "language", "gold")}
        records.append({**selected, **result, "method": "constrained", "cluster": by_scene[row["group"]]})

    (results_dir / "scored_predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
    )

    def cluster_estimates(values):
        buckets = defaultdict(list)
        for group, value in values.items():
            buckets[by_scene[group]].append(value)
        sites = [fmean(values) for _, values in sorted(buckets.items())]
        rng = random.Random(417)
        sampled = sorted(fmean(rng.choices(sites, k=len(sites))) for _ in range(2000))
        return {
            "pairs": len(values), "capture_environments": len(sites),
            "pair_weighted": fmean(values.values()), "environment_weighted": fmean(sites),
            "bootstrap_low": sampled[49], "bootstrap_high": sampled[1949],
        }

    results = []
    for language in ("en", "bn"):
        summaries = {}
        for method in ("direct", "execute", "constrained"):
            selected = [row for row in records if row["language"] == language and row["method"] == method]
            summaries[method] = summarize_groups(selected)
        for method, summary in summaries.items():
            for key in ("accuracy", "factorial_group_accuracy", "valid_answer_rate", "rule_exact", "rule_parse_valid", "value_exact"):
                if values := summary.get(key):
                    results.append({
                        "backend": backend, "language": language, "method": method,
                        "metric": key, **cluster_estimates(values),
                    })
        for method in ("direct", "execute"):
            for metric in ("accuracy", "factorial_group_accuracy"):
                first = summaries["constrained"][metric]
                second = summaries[method][metric]
                differences = {group: first[group] - second[group] for group in first}
                results.append({
                    "backend": backend, "language": language, "method": f"constrained minus {method}",
                    "metric": metric, **cluster_estimates(differences),
                })

    with (results_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    for row in results:
        if row["metric"] == "factorial_group_accuracy":
            print(row)
    print("Metrics:", results_dir / "metrics.csv")

if __name__ == "__main__":
    main()
