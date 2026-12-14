import argparse
import json

from src.common import atomic_json, digest, paths, read_json, read_rows, write_rows


INDICXNLI = {
    "id": "Divyanshu/indicxnli",
    "revision": "635b8660242e82b2ac96787c17f71953833bf1dd",
    "subset": "bn",
}


def load_source(spec, split):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(
        spec["id"], repo_type="dataset", revision=spec["revision"]
    )
    prefix = f'{spec["subset"]}/{split}'
    selected = [
        path
        for path in files
        if path.endswith(".parquet")
        and (path.startswith(prefix + "/") or path.startswith(prefix + "-"))
    ]
    if not selected:
        raise ValueError(f"No pinned files for {spec['id']}/{split}")
    urls = [
        f'hf://datasets/{spec["id"]}@{spec["revision"]}/{path}'
        for path in sorted(selected)
    ]
    return list(
        load_dataset("parquet", data_files={split: urls}, split=split)
    )


def prepare(config):
    from src.data import prepare as prepare_existing

    prepare_existing(config)
    base, _ = paths(config)
    manifest = read_json(base / "manifest.json")
    spec = config["datasets"]["xnli"]
    split = spec["split"]
    english = load_source({**spec, "subset": "en"}, split)
    bengali = load_source(INDICXNLI, split)
    if len(english) != len(bengali):
        raise ValueError("IndicXNLI alignment size mismatch")
    if any(
        int(first["label"]) != int(second["label"])
        for first, second in zip(english, bengali, strict=True)
    ):
        raise ValueError("IndicXNLI label alignment failed")
    selected = read_rows(base / "xnli/en.jsonl")
    rows = []
    for row in selected:
        source = bengali[int(row["id"])]
        rows.append({**row, "a": source["premise"], "b": source["hypothesis"]})
    write_rows(base / "xnli/bn.jsonl", rows)
    manifest["datasets"]["xnli"]["languages"]["bn"] = {
        "status": "ready",
        "rows": len(rows),
        "hash": digest(rows),
        "source": INDICXNLI,
        "provenance": "Existing English-to-Bengali machine translation; not official Bengali XNLI",
        "alignment": "Released row order and complete label-vector verification",
    }
    atomic_json(base / "manifest.json", manifest)
    print({"indicxnli_bn": len(rows)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--config", default="configs/main_bn.lock.json")
    args = parser.parse_args()
    config = json.loads(open(args.config, encoding="utf-8").read())
    prepare(config)


if __name__ == "__main__":
    main()
