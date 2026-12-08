from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from hashlib import sha256
from io import BytesIO
import json
import random
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visual_rules.dataset import load_dataset, seal_dataset
from visual_rules.photos import load_pair, write_photo_group

SOURCE_URL = "https://drive.google.com/file/d/1zTkGd6oDNxU7E7XUSl7x2GJDj06l__pY/view"
INDEX_DIGEST = "84ab6ab1598e347fc7ee7e6d96d756ee2762e57dd813e7dbcc2b432c0c5de0e2"
REVIEW_DIGEST = "b044717d0ac628fd21163b3c5b883e61a64ffec42ec154964e4086055e23a27c"
EXPECTED_DATASET = "88c3ca953d50ed1ac3289106fe682e9f237dc1f122a8d82162d4ec097340e036"


def plan_pair(row, names, profile, changing_axis, stable_comparison):
    present, absent = int(row["present_count"]), int(row["reference_count"])
    stable_count = int(row["stable_count"])
    assert present > absent == 0 and stable_count > 0
    present_rule, reference_rule = (
        (f"GE {present}", f"LE {absent}"),
        (f"GE {present}", f"GE {present + 1}"),
        (f"LE {absent}", f"GE {present}"),
        (f"LE {absent}", f"LE {present}"),
    )[profile]
    descriptions = (row["changed_object_description"], row["stable_object_description"])
    present_counts, absent_counts = (present, stable_count), (absent, stable_count)
    present_clauses = (present_rule, f"{stable_comparison} {stable_count}")
    reference_clauses = (reference_rule, f"{stable_comparison} {stable_count}")
    if changing_axis == "B":
        descriptions = descriptions[::-1]
        present_counts, absent_counts = present_counts[::-1], absent_counts[::-1]
        present_clauses, reference_clauses = present_clauses[::-1], reference_clauses[::-1]
    return {
        "id": row["id"],
        "source": SOURCE_URL + "#" + row["frame"],
        "measurement_note": f"A is the number of {descriptions[0]}. B is the number of {descriptions[1]}.",
        "original_photo": names[0],
        "edited_photo": names[1],
        "original_values": list(present_counts),
        "edited_values": list(absent_counts),
        "original_rule": f"A {present_clauses[0]} AND B {present_clauses[1]}",
        "edited_rule": f"A {reference_clauses[0]} AND B {reference_clauses[1]}",
    }


def read_review(path):
    content = path.read_bytes()
    if sha256(content).hexdigest() != REVIEW_DIGEST:
        raise ValueError("Use the unchanged frozen review CSV from the RORD study.")
    rows = list(csv.DictReader(content.decode("utf-8-sig").splitlines()))
    accepted = [row for row in rows if row["approved"] == "yes"]
    if len(rows) != 343 or len(accepted) != 173:
        raise ValueError("Expected the full audit of 343 candidates with 173 accepted pairs.")
    return accepted


def audit_members(directory, stack):
    addresses = {}
    nested = directory / "9-15.zip"
    bundle = stack.enter_context(ZipFile(nested)) if nested.is_file() else None
    for batch in range(1, 16):
        name = f"rord-audit-{batch:02d}"
        local = directory / f"{name}.zip"
        if local.is_file():
            archive = stack.enter_context(ZipFile(local))
        elif batch >= 9 and bundle is not None:
            archive = stack.enter_context(ZipFile(BytesIO(bundle.read(f"9-15/{name}.zip"))))
        else:
            raise FileNotFoundError(local)
        metadata = json.loads(archive.read(f"{name}/audit.json"))
        if (metadata["batch_number"], metadata["seed"], metadata["index_sha256"]) != (batch, 417, INDEX_DIGEST):
            raise ValueError(f"Unexpected audit provenance in {name}.zip")
        rows = csv.DictReader(archive.read(f"{name}/review.csv").decode("utf-8").splitlines())
        for row in rows:
            for side in ("present", "reference"):
                member = row[f"{side}_member"]
                addresses[member] = archive, f"{name}/{row[f'{side}_path']}"
    return addresses


def save_photos(rows, data, read_image):
    image_dir = data / "images"
    image_dir.mkdir(parents=True)
    seen = set()
    for row in rows:
        for side in ("present", "reference"):
            payload = read_image(row[f"{side}_member"])
            digest = sha256(payload).hexdigest()
            if digest in seen or digest != row[f"{side}_sha256"]:
                raise ValueError(f"Image fingerprint mismatch or duplicate for {row['id']} ({side}).")
            with Image.open(BytesIO(payload)) as image:
                if image.format != "JPEG" or image.size != (960, 540) or image.getexif().get(274, 1) != 1:
                    raise ValueError(f"Expected the archived 960 × 540 JPEG for {row['id']}.")
                image.verify()
            seen.add(digest)
            (image_dir / f"{row['id']}-{side}.jpg").write_bytes(payload)


def make_examples(rows, data):
    ordered = sorted(rows, key=lambda row: row["id"])
    random.Random(417).shuffle(ordered)
    provenance = []
    with (data / "examples.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(ordered):
            identifier = row["id"]
            profile = index % 4
            changing_axis = "A" if (index // 4) % 2 == 0 else "B"
            stable_comparison = "GE" if (index // 8 + index % 2) % 2 == 0 else "LE"
            names = [f"images/{identifier}-{side}.jpg" for side in ("present", "reference")]
            record = plan_pair(row, names, profile, changing_axis, stable_comparison)
            identifier, note, source, family, _, counts, reference_counts, rule, edited_rule = load_pair(record, data)
            write_photo_group(stream, identifier, note, source, family, names, counts, reference_counts, rule, edited_rule)
            provenance.append({
                **record, "cluster": row["capture_environment"], "recording_group": identifier.rsplit("_", 1)[0],
                "rord_frame": row["frame"], "rord_code_prefix": row["rord_code_prefix"],
                "present_member": row["present_member"], "reference_member": row["reference_member"],
                "present_sha256": row["present_sha256"], "reference_sha256": row["reference_sha256"],
                "changed_feature": changing_axis, "rule_profile": profile,
            })
    return provenance


def main():
    parser = ArgumentParser(description="Build the exact RORD study dataset from local inputs.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-zip", type=Path)
    source.add_argument("--audit-packets", type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", default=ROOT / "data" / "processed" / "rord-main-v1", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already exists: {args.output}")
    accepted = read_review(args.review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        if args.source_zip is not None:
            read_image = stack.enter_context(ZipFile(args.source_zip)).read
        else:
            addresses = audit_members(args.audit_packets, stack)

            def read_image(member):
                archive, name = addresses[member]
                return archive.read(name)

        data = staging / "data"
        save_photos(accepted, data, read_image)
        pairs = make_examples(accepted, data)
        seal_dataset(data, kind="photo", groups=len(pairs), split="rord_replication_v1")
        manifest_path = data / "manifest.json"
        manifest_path.write_bytes(manifest_path.read_bytes().replace(b"\r\n", b"\n"))
        rows, manifest, digest = load_dataset(data)
        if digest != EXPECTED_DATASET or len(rows) != 1384 or len(manifest["images"]) != 346:
            raise ValueError(f"Unexpected sealed dataset fingerprint: {digest}")
        provenance = staging / "provenance"
        provenance.mkdir()
        (provenance / "sources.json").write_text(json.dumps({
            "archive_url": SOURCE_URL, "archive_index_sha256": INDEX_DIGEST, "pairs": pairs,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        shutil.copyfile(args.review, provenance / args.review.name)
        staging.rename(args.output)
    print(f"Built {len(pairs)} pairs and {len(rows)} examples at {args.output}")
    print(f"Dataset SHA-256: {digest}")


if __name__ == "__main__":
    main()
