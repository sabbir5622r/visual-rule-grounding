from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from visual_rules.photos import import_photos

STATES = {"heldout": "visual-rule-photo-heldout", "scenediff": "scenediff-replication-v2"}


def main():
    parser = ArgumentParser()
    parser.add_argument("dataset", choices=STATES)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    name = args.dataset
    state = args.output / STATES[name]
    if state.exists():
        raise FileExistsError(state)
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(ROOT / "data" / "paper_inputs.zip") as archive, TemporaryDirectory(dir=args.output) as tmp:
        work = Path(tmp)
        review = work / "pairs.jsonl"
        review.write_bytes(archive.read(f"{name}/pairs.jsonl"))
        sources = archive.read(f"{name}/sources.json")
        pairs = {p["id"]: p for p in json.loads(sources)["pairs"]}
        for line in review.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            pair = pairs[record["id"]]
            for field, side in (("original_photo", "present"), ("edited_photo", "absent")):
                target = work / record[field]
                target.parent.mkdir(parents=True, exist_ok=True)
                source = args.source / record[field]
                if source.is_file():
                    shutil.copyfile(source, target)
                elif name == "heldout":
                    shutil.copyfile(args.source / pair["path"] / target.name, target)
                else:
                    frame = pair[f"{side}_frame"]
                    subprocess.run(["ffmpeg", "-v", "error", "-noautorotate", "-i",
                                    str(args.source / pair[f"{side}_clip"]), "-vf",
                                    rf"select=eq(n\,{frame})", "-frames:v", "1", str(target)], check=True)
        build = work / "state"
        import_photos(review, build / "data")
        if (build / "data/manifest.json").read_bytes() != archive.read(f"{name}/manifest.json"):
            raise ValueError("Dataset mismatch. Check the source revision and decoded images.")
        (build / "provenance").mkdir()
        (build / "provenance/sources.json").write_bytes(sources)
        build.rename(state)
    print(state)


if __name__ == "__main__":
    main()
