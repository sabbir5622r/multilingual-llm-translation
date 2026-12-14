import argparse
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLES = ROOT / "results" / "paper_analysis" / "tables"
CONDITIONS = ("LL", "EL", "LE", "EE")
MODELS = ("qwen", "gemma", "llama")
DATASETS = ("belebele", "xnli")
TRACKS = ("aligned", "mt_nllb", "mt_m2m")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--scoring-scores", type=Path)
    parser.add_argument("--scoring-predictions", type=Path)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def checkpoint_members(results):
    for path in sorted(results.rglob("checkpoint.json")):
        yield path.as_posix(), json.loads(path.read_text(encoding="utf-8"))
    for archive_path in sorted(results.rglob("*.zip")):
        with ZipFile(archive_path) as archive:
            for member in sorted(name for name in archive.namelist() if name.endswith("checkpoint.json")):
                yield f"{archive_path.as_posix()}!{member}", json.loads(archive.read(member))


def read_predictions(results):
    runs = {}
    rows = []
    for source, state in checkpoint_members(results):
        if state.get("status") != "complete" or state.get("smoke"):
            raise ValueError(f"Incomplete or smoke run: {source}")
        predictions = list(state.get("predictions", {}).values())
        if len(predictions) != state.get("expected"):
            raise ValueError(f"Prediction count mismatch: {source}")
        if not predictions:
            continue
        first = predictions[0]
        key = first["model"], first["dataset"], first["language"], first["track"]
        if key in runs:
            if runs[key]["signature"] != state.get("signature"):
                raise ValueError(f"Conflicting complete runs for {key}")
            continue
        runs[key] = {"source": source, "signature": state.get("signature"), "state": state}
        rows.extend(predictions)
    if not rows:
        raise ValueError(f"No complete checkpoints found under {results}")
    frame = pd.DataFrame(rows)
    frame["prediction"] = pd.to_numeric(frame.prediction, errors="coerce").fillna(-1).astype(int)
    frame["gold"] = pd.to_numeric(frame.gold, errors="raise").astype(int)
    frame["correct"] = (frame.prediction == frame.gold).astype(float)
    frame["invalid"] = (frame.prediction < 0).astype(float)
    if frame.duplicated(["model", "dataset", "language", "track", "uid"]).any():
        raise ValueError("Duplicate predictions across checkpoints")
    return frame, runs


def add_m2m_baselines(frame):
    additions = []
    for (model, dataset, language), translated in frame[frame.track == "mt_m2m"].groupby(["model", "dataset", "language"]):
        examples = set(translated.example)
        baseline = frame[(frame.model == model) & (frame.dataset == dataset) & (frame.language == language)
                         & (frame.track == "aligned") & (frame.condition == "LL") & (frame.control == "main")
                         & (frame.instruction == "en") & (frame["shift"] == 0) & frame.example.isin(examples)].copy()
        if len(baseline) != len(examples):
            raise ValueError(f"Could not match M2M100 LL baselines for {model}/{dataset}/{language}")
        baseline["track"] = "mt_m2m"
        baseline["uid"] = baseline.uid.map(lambda value: f"m2m-baseline-{value}")
        additions.append(baseline)
    return pd.concat([frame, *additions], ignore_index=True) if additions else frame


def translation_system_comparison(frame, repeats, seed):
    main = frame[(frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]
    output = []
    for model in sorted(main[main.track == "mt_m2m"].model.unique()):
        m2m = main[(main.model == model) & (main.track == "mt_m2m")]
        examples = set(m2m.example)
        nllb = main[(main.model == model) & (main.track == "mt_nllb") & main.example.isin(examples)]
        for condition in ("EL", "LE", "EE"):
            first = m2m[m2m.condition == condition]
            second = nllb[nllb.condition == condition]
            joined = first.merge(second, on=["dataset", "language", "example"],
                                 suffixes=("_m2m", "_nllb"), validate="one_to_one")
            if len(joined) != len(examples):
                raise ValueError(f"Unmatched M2M100/NLLB comparison for {model}/{condition}")
            values = joined.correct_m2m.to_numpy() - joined.correct_nllb.to_numpy()
            low, high = cluster_interval(values, joined.group_m2m.to_numpy(), repeats, seed)
            output.append({"model": model, "dataset": "belebele", "language": "bn",
                           "condition": condition, "difference": values.mean(), "low": low,
                           "high": high, "n": len(values), "clusters": joined.group_m2m.nunique()})
    return pd.DataFrame(output)


def cluster_interval(values, groups, repeats, seed):
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    pieces = [values[groups == group] for group in np.unique(groups)]
    sums = np.asarray([piece.sum(axis=0) for piece in pieces])
    sizes = np.asarray([len(piece) for piece in pieces])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        sample = rng.integers(0, len(pieces), len(pieces))
        draws.append(sums[sample].sum(axis=0) / sizes[sample].sum())
    return np.quantile(np.asarray(draws), (0.025, 0.975), axis=0)


def paired(frame):
    keys = ["model", "dataset", "language", "track", "control", "instruction", "shift", "example", "group"]
    table = frame.pivot(index=keys, columns="condition", values=["correct", "prediction"])
    return table.dropna(subset=[("correct", condition) for condition in CONDITIONS])


def effect_arrays(correct, predictions):
    baseline = correct[:, 0]
    output = {"effect_EL": correct[:, 1] - baseline, "effect_LE": correct[:, 2] - baseline,
              "effect_EE": correct[:, 3] - baseline,
              "interaction": correct[:, 3] - correct[:, 1] - correct[:, 2] + baseline}
    for index, condition in enumerate(CONDITIONS):
        output[f"accuracy_{condition}"] = correct[:, index]
        if condition != "LL":
            output[f"rescued_{condition}"] = (1 - baseline) * correct[:, index]
            output[f"harmed_{condition}"] = baseline * (1 - correct[:, index])
            output[f"disagreement_{condition}"] = (predictions[:, index] != predictions[:, 0]).astype(float)
    return output


def condition_scores(frame, repeats, seed):
    keys = ["model", "dataset", "language", "track", "control", "instruction", "shift", "condition"]
    output = []
    for names, part in frame.groupby(keys, sort=True):
        record = dict(zip(keys, names))
        low, high = cluster_interval(part.correct, part.group, repeats, seed)
        record.update(n=len(part), clusters=part.group.nunique(), accuracy=part.correct.mean(),
                      accuracy_low=float(low), accuracy_high=float(high), invalid_rate=part.invalid.mean(),
                      mean_input_tokens=part.input_tokens.mean(), mean_output_tokens=part.output_tokens.mean(),
                      mean_seconds=part.seconds.mean(), median_seconds=part.seconds.median())
        record["macro_f1"] = f1_score(part.gold, part.prediction, labels=[0, 1, 2], average="macro", zero_division=0) if record["dataset"] == "xnli" else np.nan
        output.append(record)
    return pd.DataFrame(output)


def effect_table(frame, repeats, seed):
    table = paired(frame)
    levels = ["model", "dataset", "language", "track", "control", "instruction", "shift"]
    output = []
    for names, part in table.groupby(level=levels, sort=True):
        correct = part["correct"][list(CONDITIONS)].to_numpy(float)
        predictions = part["prediction"][list(CONDITIONS)].to_numpy(int)
        groups = part.index.get_level_values("group").to_numpy()
        identity = dict(zip(levels, names))
        for metric, values in effect_arrays(correct, predictions).items():
            low, high = cluster_interval(values, groups, repeats, seed)
            output.append({**identity, "metric": metric, "estimate": values.mean(), "low": low, "high": high,
                           "n": len(values), "clusters": len(set(groups))})
        for index, condition in enumerate(CONDITIONS[1:], 1):
            for metric, mask, values in (("rescue_rate", correct[:, 0] == 0, correct[:, index]),
                                         ("harm_rate", correct[:, 0] == 1, 1 - correct[:, index])):
                selected = values[mask]
                if len(selected):
                    low, high = cluster_interval(selected, groups[mask], repeats, seed)
                    estimate = selected.mean()
                else:
                    low, high, estimate = np.nan, np.nan, np.nan
                output.append({**identity, "metric": f"{metric}_{condition}", "estimate": estimate,
                               "low": low, "high": high, "n": len(selected), "clusters": len(set(groups[mask]))})
    return pd.DataFrame(output)


def transition_table(frame):
    table = paired(frame)
    levels = ["model", "dataset", "language", "track", "control", "instruction", "shift"]
    output = []
    for names, part in table.groupby(level=levels, sort=True):
        identity = dict(zip(levels, names))
        baseline = part[("correct", "LL")].to_numpy(int)
        for condition in CONDITIONS[1:]:
            changed = part[("correct", condition)].to_numpy(int)
            categories = {"stable_wrong": (baseline == 0) & (changed == 0), "rescued": (baseline == 0) & (changed == 1),
                          "harmed": (baseline == 1) & (changed == 0), "stable_correct": (baseline == 1) & (changed == 1)}
            for outcome, mask in categories.items():
                output.append({**identity, "condition": condition, "outcome": outcome,
                               "count": int(mask.sum()), "fraction": mask.mean(), "n": len(mask)})
    return pd.DataFrame(output)


def model_comparisons(frame, repeats, seed):
    main = frame[(frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]
    output = []
    for names, part in main.groupby(["dataset", "language", "track", "condition"]):
        models = sorted(part.model.unique())
        for index, first in enumerate(models):
            for second in models[index + 1:]:
                joined = part[part.model == first].merge(part[part.model == second], on="example", suffixes=("_a", "_b"), validate="one_to_one")
                values = joined.correct_a.to_numpy() - joined.correct_b.to_numpy()
                low, high = cluster_interval(values, joined.group_a, repeats, seed)
                output.append({**dict(zip(["dataset", "language", "track", "condition"], names)), "first": first,
                               "second": second, "difference": values.mean(), "low": low, "high": high, "n": len(values)})
    return pd.DataFrame(output)


def control_comparisons(frame, repeats, seed):
    main = frame[(frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]
    variants = frame[~((frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0))]
    keys = ["model", "dataset", "language", "track", "condition", "example"]
    output = []
    for (control, instruction, shift), part in variants.groupby(["control", "instruction", "shift"]):
        joined = part.merge(main, on=keys, suffixes=("_variant", "_main"), validate="one_to_one")
        for names, group in joined.groupby(["model", "dataset", "language", "track", "condition"]):
            values = group.correct_variant.to_numpy() - group.correct_main.to_numpy()
            low, high = cluster_interval(values, group.group_main, repeats, seed)
            output.append({**dict(zip(["model", "dataset", "language", "track", "condition"], names)),
                           "control": control, "instruction": instruction, "shift": int(shift),
                           "accuracy_delta": values.mean(), "low": low, "high": high,
                           "prediction_disagreement": (group.prediction_variant != group.prediction_main).mean(), "n": len(group)})
    return pd.DataFrame(output)


def diagnostic_tables(frame):
    main = frame[(frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]
    table = paired(main)
    agreement = []
    for names, part in table.groupby(level=["model", "dataset", "language", "track"]):
        identity = dict(zip(["model", "dataset", "language", "track"], names))
        for first in CONDITIONS:
            for second in CONDITIONS:
                agreement.append({**identity, "first": first, "second": second,
                                  "agreement": (part[("prediction", first)] == part[("prediction", second)]).mean(), "n": len(part)})
    nli = []
    for names, part in main[main.dataset == "xnli"].groupby(["model", "language", "track", "condition", "gold"]):
        nli.append({**dict(zip(["model", "language", "track", "condition", "label"], names)),
                    "accuracy": part.correct.mean(), "invalid_rate": part.invalid.mean(), "n": len(part)})
    binned = main.copy()
    keys = ["model", "dataset", "track", "condition"]

    def assign_bins(values):
        ranks = values.rank(method="average", pct=True)
        codes = np.minimum(np.ceil(ranks * 4).astype(int), 4)
        return codes.map({1: "Q1 shortest", 2: "Q2", 3: "Q3", 4: "Q4 longest"})

    binned["length_bin"] = binned.groupby(keys).input_tokens.transform(assign_bins)
    lengths = binned.groupby(["model", "dataset", "track", "condition", "length_bin"], observed=True).agg(
        accuracy=("correct", "mean"), mean_input_tokens=("input_tokens", "mean"), n=("correct", "size")).reset_index()
    overlap = []
    for names, part in main.groupby(["dataset", "language", "track", "condition"]):
        models = sorted(part.model.unique())
        errors = {model: set(part[(part.model == model) & (part.correct == 0)].example) for model in models}
        for first in models:
            for second in models:
                union = errors[first] | errors[second]
                overlap.append({**dict(zip(["dataset", "language", "track", "condition"], names)),
                                "first": first, "second": second,
                                "jaccard": len(errors[first] & errors[second]) / len(union) if union else 1.0})
    return pd.DataFrame(agreement), pd.DataFrame(nli), lengths, pd.DataFrame(overlap)


def compute_table(runs):
    output = []
    for (model, dataset, language, track), run in sorted(runs.items()):
        sessions = run["state"].get("sessions", [])
        output.append({"model": model, "dataset": dataset, "language": language, "track": track,
                       "source": run["source"], "expected": run["state"].get("expected"), "sessions": len(sessions),
                       "elapsed_seconds": sum(item.get("elapsed_seconds", 0) for item in sessions),
                       "gpu_device_hours": sum(item.get("gpu_device_hours", 0) for item in sessions),
                       "estimated_cost": sum(item.get("estimated_cost", 0) for item in sessions),
                       "load_seconds": sum(item.get("load_seconds", 0) for item in sessions),
                       "gpus": "; ".join(sorted({gpu for item in sessions for gpu in item.get("gpus", [])}))})
    return pd.DataFrame(output)


def normalize_text(value):
    value = unicodedata.normalize("NFKC", str(value)).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", value).strip().strip('"')


def audit_tables(path, frame):
    audit = pd.read_csv(path, dtype=str).fillna("")
    baseline = frame[(frame.dataset == "belebele") & (frame.track == "aligned") & (frame.condition == "LL")
                     & (frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]
    baseline = baseline.sort_values("model").drop_duplicates("example")
    lookup = {(normalize_text(row.a), normalize_text(row.b)): row.example for row in baseline.itertuples()}
    identifiers = {}
    for row in audit[audit.version == "BN"].itertuples():
        key = normalize_text(row.passage), normalize_text(row.question)
        if key not in lookup:
            raise ValueError(f"Could not match audited item {row.audit_id}")
        identifiers[str(row.audit_id)] = lookup[key]
    audit["example"] = audit.audit_id.astype(str).map(identifiers)
    answers = audit[audit.version == "BN"].set_index("audit_id").supported_answer
    audit["baseline_answer"] = audit.audit_id.map(answers)
    audit["answer_present"] = audit.supported_answer.str.fullmatch("[ABCD]")
    audit["answer_preserved"] = audit.answer_present & (audit.supported_answer == audit.baseline_answer)
    summary = audit.groupby("version").agg(reviewed=("audit_id", "size"), answer_present=("answer_present", "mean"),
                                            answer_preserved=("answer_preserved", "mean")).reset_index()
    summary["version_name"] = summary.version.map({"BN": "Bangla", "Z": "Released English", "Y": "NLLB", "X": "M2M100"})
    mapping = {"aligned": "Z", "mt_nllb": "Y", "mt_m2m": "X"}
    valid_by_track = {}
    for track, version in mapping.items():
        groups = audit[audit.version.isin(["BN", version])].groupby("audit_id").answer_preserved.all()
        valid_by_track[track] = set(audit[audit.audit_id.isin(groups[groups].index)].example)
    selected = [frame[(frame.track == track) & frame.example.isin(examples)] for track, examples in valid_by_track.items()]
    coverage = pd.DataFrame([{"track": track, "reviewed_examples": audit.audit_id.nunique(), "valid_examples": len(examples)}
                             for track, examples in valid_by_track.items()])
    return audit, summary, coverage, pd.concat(selected, ignore_index=True)


def main():
    args = parse_arguments()
    frame, runs = read_predictions(args.results)
    frame = add_m2m_baselines(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    agreement, nli, lengths, overlap = diagnostic_tables(frame)
    translation_comparison = translation_system_comparison(frame, args.bootstrap_repeats, args.seed)
    tables = {"condition_scores.csv": condition_scores(frame, args.bootstrap_repeats, args.seed),
              "effects.csv": effect_table(frame, args.bootstrap_repeats, args.seed),
              "transitions.csv": transition_table(frame),
              "model_comparisons.csv": model_comparisons(frame, args.bootstrap_repeats, args.seed),
              "control_comparisons.csv": control_comparisons(frame, args.bootstrap_repeats, args.seed),
              "condition_agreement.csv": agreement, "nli_label_accuracy.csv": nli,
              "length_bins.csv": lengths, "error_overlap.csv": overlap, "compute.csv": compute_table(runs),
              "translation_system_comparison.csv": translation_comparison}
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False)
    frame.to_csv(args.output / "predictions.csv", index=False)
    if args.audit:
        audit, summary, coverage, audited = audit_tables(args.audit, frame)
        audit.to_csv(args.output / "audit_annotations.csv", index=False)
        summary.to_csv(args.output / "audit_summary.csv", index=False)
        coverage.to_csv(args.output / "audit_coverage.csv", index=False)
        condition_scores(audited, args.bootstrap_repeats, args.seed).to_csv(args.output / "audited_condition_scores.csv", index=False)
        effect_table(audited, args.bootstrap_repeats, args.seed).to_csv(args.output / "audited_effects.csv", index=False)
    if args.scoring_scores:
        pd.read_csv(args.scoring_scores).to_csv(args.output / "scoring_sensitivity_scores.csv", index=False)
    if args.scoring_predictions:
        pd.read_csv(args.scoring_predictions, low_memory=False).to_csv(args.output / "scoring_sensitivity_predictions.csv", index=False)
    manifest = {"seed": args.seed, "bootstrap_repeats": args.bootstrap_repeats, "confidence_level": 0.95,
                "resampling_unit": "passage for Belebele and aligned example group for NLI",
                "runs": [{"model": key[0], "dataset": key[1], "language": key[2], "track": key[3],
                          "source": value["source"], "expected": value["state"].get("expected")}
                         for key, value in sorted(runs.items())]}
    (args.output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(tables)} core tables for {len(runs)} complete runs to {args.output}")


if __name__ == "__main__":
    main()
