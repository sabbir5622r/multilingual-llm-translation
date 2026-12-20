import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analyze_results import CONDITIONS, DATASETS, DEFAULT_TABLES, MODELS, ROOT, TRACKS
DEFAULT_FIGURES = ROOT / "results" / "paper_analysis" / "figures"
MODEL_NAMES = {"qwen": "Qwen3", "gemma": "Gemma 3", "llama": "Llama 3.1"}
DATASET_NAMES = {"belebele": "Belebele", "xnli": "IndicXNLI"}
TRACK_NAMES = {"aligned": "Released English", "mt_nllb": "NLLB", "mt_m2m": "M2M100"}
CONDITION_NAMES = {"LL": "LL", "EL": "EL", "LE": "LE", "EE": "EE"}
MODEL_COLORS = {"qwen": "#0072B2", "gemma": "#E69F00", "llama": "#009E73"}
TRACK_COLORS = {"aligned": "#7F7F7F", "mt_nllb": "#0072B2", "mt_m2m": "#009E73"}
CONDITION_COLORS = {"LL": "#7F7F7F", "EL": "#E69F00", "LE": "#009E73", "EE": "#0072B2"}


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--all", action="store_true")
    return parser.parse_args()


def set_style(font_directory):
    font_name = "Times New Roman"
    if font_directory is not None:
        for path in font_directory.iterdir():
            if path.suffix.lower() in (".ttf", ".ttc", ".otf"):
                font_manager.fontManager.addfont(str(path))
    try:
        font_manager.findfont(font_manager.FontProperties(family=font_name), fallback_to_default=False)
    except ValueError:
        font_name = "Liberation Serif"
        print("Times New Roman unavailable. Using Liberation Serif.")
    plt.rcParams.update({"font.family": font_name, "font.size": 18, "axes.labelsize": 20,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
                         "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def read_table(folder, name, required=True):
    path = folder / name
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Run python analysis/analyze_results.py first. Missing {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def save_figure(figure, directory, name):
    for extension in ("pdf", "png"):
        figure.savefig(directory / f"{name}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(figure)


def heatmap(axis, values, rows, columns, scale, cmap="Blues", precision=1):
    values = np.asarray(values, dtype=float)
    rendered = axis.imshow(values, cmap=cmap, norm=scale, aspect="auto")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(rows)), rows)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for (row, column), value in np.ndenumerate(values):
        if np.isfinite(value):
            axis.text(column, row, f"{value:.{precision}f}", ha="center", va="center",
                      color="white" if scale(value) > 0.64 else "#222222")
    return rendered


def main_rows(frame):
    return frame[(frame.control == "main") & (frame.instruction == "en") & (frame["shift"] == 0)]


def plot_condition_accuracy(scores, directory):
    selected = main_rows(scores)
    figure, axes = plt.subplots(2, 3, figsize=(14.2, 7.8), layout="constrained")
    for row, dataset in enumerate(DATASETS):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            part = selected[(selected.dataset == dataset) & (selected.model == model)]
            tracks = [track for track in TRACKS if track in set(part.track)]
            values = [[100 * part[(part.track == track) & (part.condition == condition)].accuracy.iloc[0]
                       if len(part[(part.track == track) & (part.condition == condition)]) else np.nan
                       for condition in CONDITIONS] for track in tracks]
            rendered = heatmap(axis, values, [TRACK_NAMES[track] for track in tracks], CONDITIONS, Normalize(20, 90))
            axis.set_xlabel(f"{MODEL_NAMES[model]} · {DATASET_NAMES[dataset]}")
            axis.tick_params(labelleft=column == 0)
    figure.colorbar(rendered, ax=axes, label="Accuracy (%)", shrink=0.86)
    save_figure(figure, directory, "03_condition_accuracy")


def plot_component_effects(effects, directory):
    selected = main_rows(effects)
    selected = selected[selected.metric.isin(["effect_EL", "effect_LE", "effect_EE"])]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, layout="constrained")
    metrics = ("effect_EL", "effect_LE", "effect_EE")
    labels = ("EL − LL", "LE − LL", "EE − LL")
    for axis, (dataset, track) in zip(axes.flat, ((d, t) for d in DATASETS for t in ("aligned", "mt_nllb")), strict=True):
        axis.axvline(0, color="0.55", linewidth=1)
        for model_index, model in enumerate(MODELS):
            for offset, metric, label in zip((-0.18, 0, 0.18), metrics, labels, strict=True):
                row = selected[(selected.dataset == dataset) & (selected.track == track) &
                               (selected.model == model) & (selected.metric == metric)]
                if row.empty:
                    continue
                item = row.iloc[0]
                axis.errorbar(100 * item.estimate, model_index + offset,
                              xerr=[[100 * (item.estimate - item.low)], [100 * (item.high - item.estimate)]],
                              fmt="o", capsize=3, color=CONDITION_COLORS[metric[-2:]], label=label)
        axis.set_yticks(range(len(MODELS)), [MODEL_NAMES[model] for model in MODELS])
        axis.set_xlabel(f"{DATASET_NAMES[dataset]} · {TRACK_NAMES[track]}\nChange from LL (pp)")
        axis.grid(axis="x", color="0.9")
        axis.set_axisbelow(True)
    axes[0, 0].invert_yaxis()
    handles = [Line2D([], [], marker="o", linestyle="none", color=CONDITION_COLORS[c], label=l)
               for c, l in zip(("EL", "LE", "EE"), labels, strict=True)]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    save_figure(figure, directory, "04_component_effects")


def plot_interactions(effects, directory):
    selected = main_rows(effects)
    selected = selected[selected.metric == "interaction"]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True, layout="constrained")
    positions = np.arange(len(MODELS))
    for axis, dataset in zip(axes, DATASETS, strict=True):
        axis.axvline(0, color="0.55", linewidth=1)
        for offset, track in zip((-0.18, 0, 0.18), TRACKS, strict=True):
            part = selected[(selected.dataset == dataset) & (selected.track == track)].set_index("model")
            available = [model for model in MODELS if model in part.index]
            if not available:
                continue
            y = np.array([MODELS.index(model) for model in available]) + offset
            center = 100 * np.array([part.loc[model].estimate for model in available])
            low = 100 * np.array([part.loc[model].low for model in available])
            high = 100 * np.array([part.loc[model].high for model in available])
            axis.errorbar(center, y, xerr=np.stack((center - low, high - center)), fmt="o", capsize=4,
                          color=TRACK_COLORS[track], label=TRACK_NAMES[track])
        axis.set_yticks(positions, [MODEL_NAMES[model] for model in MODELS])
        axis.set_xlabel(f"{DATASET_NAMES[dataset]}\nInteraction, I (pp)")
        axis.grid(axis="x", color="0.9")
    axes[0].invert_yaxis()
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, -0.02))
    save_figure(figure, directory, "05_component_interaction")


def plot_rescue_harm(effects, directory):
    selected = main_rows(effects)
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), layout="constrained")
    for axis, (dataset, track) in zip(axes.flat, ((d, t) for d in DATASETS for t in ("aligned", "mt_nllb")), strict=True):
        width = 0.12
        positions = np.arange(len(MODELS))
        for condition_index, condition in enumerate(CONDITIONS[1:]):
            rescue = selected[(selected.dataset == dataset) & (selected.track == track) &
                              (selected.metric == f"rescue_rate_{condition}")].set_index("model")
            harm = selected[(selected.dataset == dataset) & (selected.track == track) &
                            (selected.metric == f"harm_rate_{condition}")].set_index("model")
            values = [100 * (rescue.loc[m].estimate - harm.loc[m].estimate) if m in rescue.index and m in harm.index else np.nan for m in MODELS]
            axis.bar(positions + (condition_index - 1) * width, values, width=width,
                     color=CONDITION_COLORS[condition], label=condition)
        axis.axhline(0, color="0.45", linewidth=0.9)
        axis.set_xticks(positions, [MODEL_NAMES[m] for m in MODELS], rotation=18)
        axis.set_ylabel("Rescue minus harm (pp)")
        axis.set_title(f"{DATASET_NAMES[dataset]} · {TRACK_NAMES[track]}")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, -0.02))
    save_figure(figure, directory, "06_rescue_harm_balance")


def plot_transitions(transitions, directory):
    selected = main_rows(transitions)
    selected = selected[(selected.dataset == "belebele") & (selected.condition == "EE")]
    order = [(model, track) for model in MODELS for track in ("aligned", "mt_nllb")]
    colors = {"stable_wrong": "#D7D7D7", "rescued": "#009E73", "harmed": "#D55E00", "stable_correct": "#7DB5D8"}
    figure, axis = plt.subplots(figsize=(10.8, 5.8), layout="constrained")
    left = np.zeros(len(order))
    for outcome in colors:
        values = []
        for model, track in order:
            row = selected[(selected.model == model) & (selected.track == track) & (selected.outcome == outcome)]
            values.append(100 * row.fraction.iloc[0])
        axis.barh(range(len(order)), values, left=left, color=colors[outcome], label=outcome.replace("_", " "))
        left += values
    axis.set_yticks(range(len(order)), [f"{MODEL_NAMES[m]} · {TRACK_NAMES[t]}" for m, t in order])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Examples by LL → EE outcome (%)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    save_figure(figure, directory, "07_prediction_transitions")


def plot_track_gap(scores, directory):
    selected = main_rows(scores)
    aligned = selected[selected.track == "aligned"]
    nllb = selected[selected.track == "mt_nllb"]
    merged = nllb.merge(aligned, on=["model", "dataset", "language", "condition"], suffixes=("_nllb", "_aligned"))
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True, layout="constrained")
    for axis, dataset in zip(axes, DATASETS, strict=True):
        part = merged[merged.dataset == dataset]
        positions = np.arange(len(MODELS))
        for offset, condition in zip((-0.18, -0.06, 0.06, 0.18), CONDITIONS, strict=True):
            values = [100 * (part[(part.model == model) & (part.condition == condition)].accuracy_nllb.iloc[0]
                             - part[(part.model == model) & (part.condition == condition)].accuracy_aligned.iloc[0]) for model in MODELS]
            axis.scatter(values, positions + offset, color=CONDITION_COLORS[condition], label=condition, s=55)
        axis.axvline(0, color="0.5", linewidth=1)
        axis.set_yticks(positions, [MODEL_NAMES[m] for m in MODELS])
        axis.set_xlabel(f"{DATASET_NAMES[dataset]}\nNLLB minus released English (pp)")
        axis.grid(axis="x", color="0.9")
    axes[0].invert_yaxis()
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save_figure(figure, directory, "08_released_vs_nllb")


def plot_translation_replication(comparison, directory):
    if comparison.empty:
        return
    models = [model for model in ("qwen", "gemma") if model in set(comparison.model)]
    figure, axis = plt.subplots(figsize=(9.8, 5.2), layout="constrained")
    positions = np.arange(len(models))
    for offset, condition in zip((-0.18, 0, 0.18), ("EL", "LE", "EE"), strict=True):
        part = comparison[comparison.condition == condition].set_index("model")
        center = 100 * np.array([part.loc[model].difference for model in models])
        low = 100 * np.array([part.loc[model].low for model in models])
        high = 100 * np.array([part.loc[model].high for model in models])
        axis.errorbar(center, positions + offset, xerr=np.stack((center - low, high - center)),
                      fmt="o", capsize=4, color=CONDITION_COLORS[condition], label=condition)
    axis.axvline(0, color="0.5", linewidth=1)
    axis.set_yticks(positions, [MODEL_NAMES[model] for model in models])
    axis.invert_yaxis()
    axis.set_xlabel("M2M100 minus NLLB accuracy (percentage points)")
    axis.grid(axis="x", color="0.9")
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_figure(figure, directory, "09_translation_system_replication")


def plot_model_rankings(scores, directory):
    selected = main_rows(scores)
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.7), layout="constrained")
    for axis, (dataset, track) in zip(axes.flat, ((d, t) for d in DATASETS for t in ("aligned", "mt_nllb")), strict=True):
        part = selected[(selected.dataset == dataset) & (selected.track == track)]
        for model in MODELS:
            row = part[part.model == model].set_index("condition")
            axis.plot(CONDITIONS, [100 * row.loc[c].accuracy for c in CONDITIONS], marker="o",
                      color=MODEL_COLORS[model], linewidth=2, label=MODEL_NAMES[model])
        axis.set_title(f"{DATASET_NAMES[dataset]} · {TRACK_NAMES[track]}")
        axis.set_ylabel("Accuracy (%)")
        axis.grid(axis="y", color="0.9")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, -0.02))
    save_figure(figure, directory, "10_model_ranking_profiles")


def plot_invalid(scores, directory):
    selected = main_rows(scores)
    selected = selected[selected.track.isin(["aligned", "mt_nllb"])]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True, layout="constrained")
    for axis, dataset in zip(axes, DATASETS, strict=True):
        part = selected[selected.dataset == dataset]
        positions = np.arange(len(MODELS))
        width = 0.1
        for index, condition in enumerate(CONDITIONS):
            values = [100 * part[(part.model == model) & (part.track == "mt_nllb") &
                                 (part.condition == condition)].invalid_rate.iloc[0] for model in MODELS]
            axis.bar(positions + (index - 1.5) * width, values, width=width,
                     color=CONDITION_COLORS[condition], label=condition)
        axis.set_xticks(positions, [MODEL_NAMES[m] for m in MODELS], rotation=18)
        axis.set_xlabel(DATASET_NAMES[dataset])
        axis.set_ylabel("Invalid outputs (%)")
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save_figure(figure, directory, "11_invalid_outputs")


def plot_controls(controls, directory, control_name, filename, label):
    selected = controls[controls.control == control_name]
    if selected.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, layout="constrained")
    for axis, dataset in zip(axes, DATASETS, strict=True):
        part = selected[(selected.dataset == dataset) & (selected.track == "aligned")]
        positions = np.arange(len(MODELS))
        for offset, condition in zip((-0.18, -0.06, 0.06, 0.18), CONDITIONS, strict=True):
            values = [100 * part[(part.model == model) & (part.condition == condition)].accuracy_delta.mean() for model in MODELS]
            axis.scatter(values, positions + offset, color=CONDITION_COLORS[condition], s=55, label=condition)
        axis.axvline(0, color="0.5", linewidth=1)
        axis.set_yticks(positions, [MODEL_NAMES[m] for m in MODELS])
        axis.set_xlabel(f"{DATASET_NAMES[dataset]}\n{label} (pp)")
        axis.grid(axis="x", color="0.9")
    axes[0].invert_yaxis()
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    save_figure(figure, directory, filename)


def plot_option_order(controls, directory):
    selected = controls[(controls.control == "order") & (controls.dataset == "belebele") & (controls.track == "aligned")]
    if selected.empty:
        return
    figure, axis = plt.subplots(figsize=(9.8, 5.1), layout="constrained")
    for model in MODELS:
        part = selected[selected.model == model].groupby("shift").accuracy_delta.mean().sort_index()
        axis.plot(part.index, 100 * part.values, marker="o", linewidth=2, color=MODEL_COLORS[model], label=MODEL_NAMES[model])
    axis.axhline(0, color="0.5", linewidth=1)
    axis.set_xticks((1, 2, 3), ("Shift 1", "Shift 2", "Shift 3"))
    axis.set_ylabel("Accuracy change from original order (pp)")
    axis.set_xlabel("Cyclic option-order shift")
    axis.grid(axis="y", color="0.9")
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.19))
    save_figure(figure, directory, "08_option_order_sensitivity")


def plot_scoring_sensitivity(scoring, directory):
    if scoring.empty:
        return
    pivot = scoring.pivot_table(index=["model", "dataset", "track", "condition"],
                                columns="scorer", values="accuracy_pct").reset_index()
    if not {"strict", "diagnostic"}.issubset(pivot.columns):
        return
    pivot["gain"] = pivot.diagnostic - pivot.strict
    selected = pivot[pivot.dataset == "belebele"]
    if len(selected) != 24 or selected.loc[selected.model == "gemma", "gain"].ne(0).any():
        raise ValueError("Check Gemma scores before omitting its panel")
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True, layout="constrained")
    for axis, model in zip(axes, ("qwen", "llama"), strict=True):
        part = selected[selected.model == model]
        for track in ("aligned", "mt_nllb"):
            row = part[part.track == track].set_index("condition").reindex(CONDITIONS)
            axis.plot(CONDITIONS, row.gain, marker="o", linewidth=2,
                      color=TRACK_COLORS[track], label=TRACK_NAMES[track])
        axis.axhline(0, color="0.5", linewidth=1)
        axis.set_xlabel(MODEL_NAMES[model])
        axis.grid(axis="y", color="0.9")
    axes[0].set_ylabel("Diagnostic minus strict accuracy (points)")
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    save_figure(figure, directory, "07_scoring_sensitivity")


def plot_audit(summary, directory):
    if summary.empty:
        return
    order = [name for name in ("Bangla", "Released English", "NLLB", "M2M100") if name in set(summary.version_name)]
    part = summary.set_index("version_name").loc[order]
    figure, axis = plt.subplots(figsize=(9.2, 4.7), layout="constrained")
    positions = np.arange(len(order))
    axis.bar(positions - 0.18, 100 * part.answer_present, width=0.36, color="#7DB5D8", label="Answer identifiable")
    axis.bar(positions + 0.18, 100 * part.answer_preserved, width=0.36, color="#009E73", label="Answer preserved")
    axis.set_xticks(positions, order)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Audited examples (%)")
    axis.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_figure(figure, directory, "16_translation_validity_audit")


def plot_audited_subset(full_scores, audited_scores, directory):
    if audited_scores.empty:
        return
    full = main_rows(full_scores)
    audited = main_rows(audited_scores)
    merged = audited.merge(full, on=["model", "dataset", "language", "track", "condition"], suffixes=("_audit", "_full"))
    merged = merged[merged.dataset == "belebele"]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, layout="constrained")
    for axis, track in zip(axes, ("aligned", "mt_nllb"), strict=True):
        part = merged[merged.track == track]
        for model in MODELS:
            row = part[part.model == model].set_index("condition")
            if row.empty:
                continue
            axis.plot(CONDITIONS, 100 * (row.accuracy_audit - row.accuracy_full), marker="o",
                      color=MODEL_COLORS[model], linewidth=2, label=MODEL_NAMES[model])
        axis.axhline(0, color="0.5", linewidth=1)
        axis.set_xlabel(f"{TRACK_NAMES[track]}\nAudited-valid minus complete set (pp)")
        axis.grid(axis="y", color="0.9")
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, -0.03))
    save_figure(figure, directory, "17_audited_valid_subset")


def plot_nli(scores, labels, directory):
    selected = main_rows(scores)
    selected = selected[(selected.dataset == "xnli") & selected.track.isin(["aligned", "mt_nllb"])]
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True, layout="constrained")
    for axis, track in zip(axes, ("aligned", "mt_nllb"), strict=True):
        part = selected[selected.track == track]
        for model in MODELS:
            row = part[part.model == model].set_index("condition")
            axis.plot(CONDITIONS, 100 * row.macro_f1, marker="o", linewidth=2,
                      color=MODEL_COLORS[model], label=MODEL_NAMES[model])
        axis.set_xlabel(f"{TRACK_NAMES[track]}\nMacro-F1 (%)")
        axis.grid(axis="y", color="0.9")
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, -0.03))
    save_figure(figure, directory, "18_nli_macro_f1")
    selected_labels = labels[(labels.track == "mt_nllb") & (labels.condition == "EE")]
    table = selected_labels.pivot(index="model", columns="label", values="accuracy").reindex(MODELS)
    figure, axis = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    rendered = heatmap(axis, 100 * table.values, [MODEL_NAMES[m] for m in MODELS],
                       ("Entailment", "Neutral", "Contradiction"), Normalize(0, 100))
    figure.colorbar(rendered, ax=axis, label="Label accuracy (%)")
    save_figure(figure, directory, "19_nli_label_accuracy")


def plot_agreement(agreement, directory):
    selected = agreement[(agreement.dataset == "belebele") & (agreement.track == "mt_nllb")]
    figure, axes = plt.subplots(1, 3, figsize=(13.7, 4.1), layout="constrained")
    for axis, model in zip(axes, MODELS, strict=True):
        part = selected[selected.model == model].pivot(index="first", columns="second", values="agreement").reindex(index=CONDITIONS, columns=CONDITIONS)
        rendered = heatmap(axis, 100 * part.values, CONDITIONS, CONDITIONS, Normalize(0, 100), cmap="Purples")
        axis.set_xlabel(MODEL_NAMES[model])
    figure.colorbar(rendered, ax=axes, label="Prediction agreement (%)", shrink=0.86)
    save_figure(figure, directory, "12_condition_prediction_agreement")


def plot_length(lengths, directory):
    selected = lengths[(lengths.dataset == "belebele") & (lengths.track == "mt_nllb")]
    figure, axes = plt.subplots(1, 3, figsize=(13.7, 4.1), sharey=True, layout="constrained")
    order = ("Q1 shortest", "Q2", "Q3", "Q4 longest")
    for axis, model in zip(axes, MODELS, strict=True):
        part = selected[selected.model == model]
        for condition in CONDITIONS:
            row = part[part.condition == condition].set_index("length_bin").reindex(order)
            axis.plot(range(4), 100 * row.accuracy, marker="o", color=CONDITION_COLORS[condition], label=condition)
        axis.set_xticks(range(4), ("Q1", "Q2", "Q3", "Q4"))
        axis.set_xlabel(MODEL_NAMES[model])
        axis.grid(axis="y", color="0.9")
    axes[0].set_ylabel("Accuracy (%)")
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
                  bbox_to_anchor=(0.5, -0.04))
    save_figure(figure, directory, "21_accuracy_by_input_length")


def plot_tokens_latency(predictions, directory):
    selected = main_rows(predictions)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    positions = np.arange(len(MODELS))
    for axis, metric, label, filename in ((axes[0], "input_tokens", "Input tokens", ""),
                                          (axes[1], "seconds", "Seconds per prediction", "")):
        for offset, track in zip((-0.13, 0.13), ("aligned", "mt_nllb"), strict=True):
            part = selected[selected.track == track]
            values = [part[part.model == model][metric].median() for model in MODELS]
            axis.scatter(values, positions + offset, s=65, color=TRACK_COLORS[track], label=TRACK_NAMES[track])
        axis.set_yticks(positions, [MODEL_NAMES[m] for m in MODELS])
        axis.set_xlabel(label)
        axis.grid(axis="x", color="0.9")
    axes[0].invert_yaxis()
    figure.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    save_figure(figure, directory, "22_tokens_and_latency")


def plot_compute(compute, directory):
    main = compute.groupby("model").agg(
        gpu_hours=("gpu_device_hours", "sum"), elapsed=("elapsed_seconds", "sum")).reindex(MODELS)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True, layout="constrained")
    positions = np.arange(len(MODELS))
    for axis, values, label in ((axes[0], main.gpu_hours, "Logged GPU-device hours"),
                                (axes[1], main.elapsed / 3600, "Summed wall-clock hours")):
        axis.hlines(positions, 0, values, color="0.82", linewidth=2)
        axis.scatter(values, positions, s=75, color=[MODEL_COLORS[m] for m in MODELS])
        for value, position in zip(values, positions, strict=True):
            axis.annotate(f"{value:.2f}", (value, position), xytext=(7, 0), textcoords="offset points", va="center")
        axis.set_yticks(positions, [MODEL_NAMES[m] for m in MODELS])
        axis.set_xlabel(label)
        axis.set_xlim(0, max(values) * 1.25)
    axes[0].invert_yaxis()
    save_figure(figure, directory, "23_compute_budget")


def plot_error_overlap(overlap, directory):
    selected = overlap[(overlap.dataset == "belebele") & (overlap.track == "mt_nllb") & (overlap.condition == "EE")]
    table = selected.pivot(index="first", columns="second", values="jaccard").reindex(index=MODELS, columns=MODELS)
    figure, axis = plt.subplots(figsize=(7.3, 5.3), layout="constrained")
    rendered = heatmap(axis, 100 * table.values, [MODEL_NAMES[m] for m in MODELS], [MODEL_NAMES[m] for m in MODELS],
                       Normalize(0, 100), cmap="Greens")
    figure.colorbar(rendered, ax=axis, label="Error-set Jaccard overlap (%)")
    save_figure(figure, directory, "24_cross_model_error_overlap")


def write_figure_manifest(directory):
    rows = []
    for path in sorted(directory.glob("*.pdf")):
        rows.append({"figure": path.stem, "pdf": path.name, "png": f"{path.stem}.png"})
    with (directory / "figure_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("figure", "pdf", "png"))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_arguments()
    set_style(args.font_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    import paper_plots

    with plt.rc_context():
        paper_plots.render(args.tables, args.output, args.font_dir)
    controls = read_table(args.tables, "control_comparisons.csv")
    plot_controls(controls, args.output, "removed", "09_removed_component_control", "Removed minus main")
    plot_controls(controls, args.output, "instruction", "10_instruction_language_control", "Bangla instruction minus English")
    plot_option_order(controls, args.output)
    plot_scoring_sensitivity(read_table(args.tables, "scoring_sensitivity_scores.csv"), args.output)
    plot_agreement(read_table(args.tables, "condition_agreement.csv"), args.output)
    write_figure_manifest(args.output)
    if not args.all:
        return
    args.output = args.output / "supplementary"
    args.output.mkdir(exist_ok=True)
    tables = {name: read_table(args.tables, f"{name}.csv") for name in (
        "condition_scores", "effects", "transitions", "model_comparisons", "control_comparisons",
        "condition_agreement", "nli_label_accuracy", "length_bins", "error_overlap", "compute", "predictions",
        "translation_system_comparison")}
    optional = {name: read_table(args.tables, f"{name}.csv", required=False) for name in (
        "scoring_sensitivity_scores", "audit_summary", "audited_condition_scores")}
    plot_condition_accuracy(tables["condition_scores"], args.output)
    plot_component_effects(tables["effects"], args.output)
    plot_interactions(tables["effects"], args.output)
    plot_rescue_harm(tables["effects"], args.output)
    plot_transitions(tables["transitions"], args.output)
    plot_track_gap(tables["condition_scores"], args.output)
    plot_translation_replication(tables["translation_system_comparison"], args.output)
    plot_model_rankings(tables["condition_scores"], args.output)
    plot_invalid(tables["condition_scores"], args.output)
    plot_controls(tables["control_comparisons"], args.output, "removed", "12_removed_component_control", "Removed minus main")
    plot_controls(tables["control_comparisons"], args.output, "instruction", "13_instruction_language_control", "Bangla instruction minus English")
    plot_option_order(tables["control_comparisons"], args.output)
    plot_scoring_sensitivity(optional["scoring_sensitivity_scores"], args.output)
    plot_audit(optional["audit_summary"], args.output)
    plot_audited_subset(tables["condition_scores"], optional["audited_condition_scores"], args.output)
    plot_nli(tables["condition_scores"], tables["nli_label_accuracy"], args.output)
    plot_agreement(tables["condition_agreement"], args.output)
    plot_length(tables["length_bins"], args.output)
    plot_tokens_latency(tables["predictions"], args.output)
    plot_compute(tables["compute"], args.output)
    plot_error_overlap(tables["error_overlap"], args.output)
    write_figure_manifest(args.output)
    print(f"Saved PDF and 300-DPI PNG figures to {args.output}")


if __name__ == "__main__":
    main()
