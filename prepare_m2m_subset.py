import argparse
import json

from src.common import atomic_json, digest, paths, read_json, read_rows, write_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2m_belebele.lock.json")
    args = parser.parse_args()
    config = json.loads(open(args.config, encoding="utf-8").read())
    base, _ = paths(config)
    path = base / "conditions.jsonl"
    rows = read_rows(path)
    filtered = [
        row
        for row in rows
        if not (row["track"] == "mt_m2m" and row["condition"] == "LL")
    ]
    translated = [row for row in filtered if row["track"] == "mt_m2m"]
    examples = {row["example"] for row in translated}
    groups = {row["group"] for row in translated}
    if len(examples) != 188 or len(groups) != 100:
        raise ValueError(
            f"Unexpected M2M100 subset: {len(examples)} examples, {len(groups)} groups"
        )
    if {row["condition"] for row in translated} != {"EL", "LE", "EE"}:
        raise ValueError("M2M100 replication must contain EL, LE, and EE only")
    write_rows(path, filtered)
    manifest = read_json(base / "conditions.manifest.json")
    manifest.update(
        {
            "hash": digest(filtered),
            "rows": len(filtered),
            "m2m_examples": len(examples),
            "m2m_groups": len(groups),
            "ll_policy": "reuse matched aligned LL predictions during analysis",
        }
    )
    atomic_json(base / "conditions.manifest.json", manifest)
    print({"m2m_rows": len(translated), "examples": len(examples), "groups": len(groups)})


if __name__ == "__main__":
    main()
