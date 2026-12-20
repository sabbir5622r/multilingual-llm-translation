import argparse

from src.common import atomic_json, digest, paths, read_json, read_rows, write_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2m_belebele.lock.json")
    args = parser.parse_args()
    config = read_json(args.config)
    base, _ = paths(config)
    path = base / "conditions.jsonl"
    rows = read_rows(path)
    sample = read_json(config["sample_file"])
    filtered = [r for r in rows if r["track"] == "mt_m2m" and r["condition"] != "LL"]
    examples = {r["example"] for r in filtered}
    groups = {r["group"] for r in filtered}
    if examples != set(sample["examples"]) or groups != set(sample["groups"]):
        raise ValueError("Replication IDs differ from the frozen sample")
    if len(examples) != 188 or len(groups) != 100 or len(filtered) != 564:
        raise ValueError("Expected 564 rows from 188 examples and 100 groups")
    expected = {(key, condition, "main", "en", 0) for key in examples for condition in ("EL", "LE", "EE")}
    if {(r["example"], r["condition"], r["control"], r["instruction"], r["shift"]) for r in filtered} != expected:
        raise ValueError("Invalid M2M100 conditions")
    manifest = read_json(base / "conditions.manifest.json")
    if manifest["hash"] != digest(rows) or manifest["config_hash"] != digest(config):
        raise ValueError("Invalid condition manifest")
    write_rows(path, filtered)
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
    print({"m2m_rows": len(filtered), "examples": len(examples), "groups": len(groups)})


if __name__ == "__main__":
    main()
