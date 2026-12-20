from functools import wraps

import make_figures as base
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


MODELS = ("qwen", "gemma", "llama")

NAMES = (
    "Qwen3 4B",
    "Gemma 3 4B",
    "Llama 3.1 8B"
)

COLORS = (
    "#2176AC",
    "#C95214",
    "#368D69"
)

MARKERS = ("o", "s", "^")

DATASETS = {
    "belebele": "Belebele",
    "xnli": "IndicXNLI"
}

TRACKS = {
    "aligned": "Released English",
    "mt_nllb": "NLLB"
}

CONDITIONS = ("LL", "EL", "LE", "EE")

METRICS = (
    "effect_EL",
    "effect_LE",
    "effect_EE",
    "interaction"
)




def style(font_dir):
    base.set_style(font_dir)

    plt.rcParams.update({
        "font.size": 20,
        "axes.titlesize": 21,
        "axes.labelsize": 21,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 19,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "axes.titlepad": 9,
        "grid.color": "#DFE4E8",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 120,
        "savefig.dpi": 300
    })


def read(folder, name):
    data = base.read_table(folder, name + ".csv")

    if "language" in data:
        data = data[data.language == "bn"]

    if data.empty:
        raise ValueError(f"No data in {name}.csv")

    return data


def indexed(folder, name, keys):
    data = base.main_rows(read(folder, name))

    data = data[data.track.isin(TRACKS)]

    return data.set_index(
        ["dataset", "track", "model", *keys],
        verify_integrity=True
    )


def percent(value):
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(
            f"Expected a fraction between 0 and 1, got {value}"
        )

    return 100 * value


def legend(fig, handles):
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, 1),
        columnspacing=1.3,
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0
    )


def save(fig, folder, name):
    base.save_figure(fig, folder, name)

    print(f"Saved {name}", flush=True)


def accuracy(scores, folder):
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(17.6, 4.65),
        sharey=True
    )

    fig.subplots_adjust(
        left=0.065,
        right=0.99,
        top=0.74,
        bottom=0.15,
        wspace=0.12
    )

    for i, (dataset, title) in enumerate(DATASETS.items()):
        for j, (track, source) in enumerate(TRACKS.items()):

            ax = axes[2 * i + j]

            chance = 25 if dataset == "belebele" else 100 / 3

            ax.axhline(
                chance,
                color="0.45",
                linestyle="--",
                linewidth=1.5
            )

            for k, model in enumerate(MODELS):

                values = [
                    percent(
                        scores.at[
                            (dataset, track, model, condition),
                            "accuracy"
                        ]
                    )
                    for condition in CONDITIONS
                ]

                ax.plot(
                    CONDITIONS,
                    values,
                    label=NAMES[k],
                    color=COLORS[k],
                    marker=MARKERS[k],
                    markersize=9,
                    linewidth=2.8
                )

            ax.set_title(
                f"{title} — {source}",
                fontsize=18
            )

            ax.set_ylim(20, 100)

            ax.set_yticks(
                range(20, 101, 20)
            )

            ax.margins(x=0.09)

            ax.grid(axis="y")

    axes[0].set_ylabel("Accuracy (%)")

    legend(
        fig,
        axes[0].get_legend_handles_labels()[0]
    )

    save(
        fig,
        folder,
        "01_condition_profiles"
    )


def combined(transitions, audit, folder):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5.55)
    )

    fig.subplots_adjust(
        left=0.06,
        right=0.99,
        top=0.69,
        bottom=0.18,
        wspace=0.24
    )

    series = [
        (
            "aligned",
            "rescued",
            "#65ACD4",
            "Released rescued"
        ),
        (
            "aligned",
            "harmed",
            "#EF8767",
            "Released harmed"
        ),
        (
            "mt_nllb",
            "rescued",
            "#216AA1",
            "NLLB rescued"
        ),
        (
            "mt_nllb",
            "harmed",
            "#BB2836",
            "NLLB harmed"
        )
    ]

    peak = 0

    x = np.arange(3)

    for ax, (dataset, title) in zip(
        axes[:2],
        DATASETS.items()
    ):

        for i, (track, outcome, color, label) in enumerate(series):

            values = [
                percent(
                    transitions.at[
                        (dataset, track, model, "EE", outcome),
                        "fraction"
                    ]
                )
                for model in MODELS
            ]

            peak = max(
                peak,
                max(values)
            )

            ax.bar(
                x + (i - 1.5) * 0.2,
                values,
                width=0.19,
                color=color,
                label=label
            )

        ax.set_xticks(
            x,
            ["Qwen", "Gemma", "Llama"]
        )

        ax.set_title(title)

        ax.grid(axis="y")

    for ax in axes[:2]:
        ax.set_ylim(
            0,
            min(
                100,
                max(
                    10,
                    10 * np.ceil((peak + 1) / 10)
                )
            )
        )

    axes[0].set_ylabel("All examples (%)")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.35, 1),
        borderaxespad=0,
        fontsize=18
    )

    ax = axes[2]

    versions = [
        "Bangla",
        "Released English",
        "NLLB",
        "M2M100"
    ]

    data = audit.set_index(
        "version_name",
        verify_integrity=True
    ).loc[versions]

    if "reviewed" in data and data.reviewed.nunique() != 1:
        raise ValueError(
            "Audit versions have unequal sample sizes"
        )

    for offset, column, color, label in [
        (
            -0.21,
            "answer_present",
            "#95BED8",
            "Answer identifiable"
        ),
        (
            0.21,
            "answer_preserved",
            "#306886",
            "Answer preserved"
        )
    ]:

        values = data[column].map(percent)

        bars = ax.bar(
            np.arange(4) + offset,
            values,
            width=0.4,
            color=color,
            label=label
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=14,
            padding=3
        )

    ax.set_xticks(
        range(4),
        [
            "Bangla",
            "Released\nEnglish",
            "NLLB",
            "M2M100"
        ],
        fontsize=17
    )

    ax.set_ylim(0, 106)

    ax.set_yticks(
        range(0, 101, 20)
    )

    ax.set_title("Answer preservation")

    ax.set_ylabel("Audited examples (%)")

    ax.grid(axis="y")

    fig.legend(
        *ax.get_legend_handles_labels(),
        ncol=1,
        loc="upper center",
        bbox_to_anchor=(0.855, 1),
        borderaxespad=0,
        fontsize=18
    )

    save(
        fig,
        folder,
        "04_06_rescue_harm_audit"
    )




def plot_english_source_comparison(scores, comparison, folder):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 5.2)
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.78,
        bottom=0.21,
        wspace=0.23
    )

    ax = axes[0]

    positions = np.arange(len(MODELS))
    width = 0.32

    dataset_colors = {
        "belebele": "#4477AA",
        "xnli": "#CC6677"
    }

    maximum = 0

    for i, (dataset, title) in enumerate(DATASETS.items()):

        values = []

        for model in MODELS:

            released = scores.at[
                (dataset, "aligned", model, "EE"),
                "accuracy"
            ]

            translated = scores.at[
                (dataset, "mt_nllb", model, "EE"),
                "accuracy"
            ]

            values.append(
                100 * (released - translated)
            )

        maximum = max(maximum, max(values))

        bars = ax.bar(
            positions + (i - 0.5) * width,
            values,
            width=width,
            color=dataset_colors[dataset],
            label=title,
            edgecolor="white",
            linewidth=0.6
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=17,
            padding=4
        )

    ax.set_xticks(
        positions,
        NAMES,
        fontsize=18
    )

    ax.set_ylabel(
        "Accuracy difference (pp)",
        fontsize=20
    )

    ax.set_ylim(
        min(0, ax.get_ylim()[0]),
        maximum * 1.22
    )

    ax.set_xlabel(
        "(a) Released EE minus NLLB EE",
        fontsize=20,
        labelpad=12
    )

    ax.grid(
        axis="y",
        color="#E3E6E8",
        linewidth=0.8
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=19,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.5
    )

    ax = axes[1]

    selected = comparison[
        comparison.dataset == "belebele"
    ]

    selected = selected.set_index(
        ["model", "condition"],
        verify_integrity=True
    )

    conditions = ("EL", "LE", "EE")
    models = ("qwen", "gemma")

    positions = np.arange(len(conditions))

    for i, model in enumerate(models):

        model_index = MODELS.index(model)

        for j, condition in enumerate(conditions):

            row = selected.loc[
                (model, condition)
            ]

            center = 100 * row["difference"]
            lower = 100 * row["low"]
            upper = 100 * row["high"]

            if not np.isfinite([center, lower, upper]).all():
                raise ValueError(
                    f"Invalid comparison for {model}/{condition}"
                )

            y = positions[j] + (i - 0.5) * 0.22

            ax.hlines(
                y,
                lower,
                upper,
                color=COLORS[model_index],
                linewidth=2.2
            )

            ax.plot(
                [lower, upper],
                [y, y],
                "|",
                color=COLORS[model_index],
                markersize=9,
                markeredgewidth=1.6
            )

            ax.plot(
                center,
                y,
                marker="o",
                color=COLORS[model_index],
                markersize=9,
                linestyle="none",
                label=NAMES[model_index] if j == 0 else None
            )

    ax.axvline(
        0,
        color="#666666",
        linewidth=1.3,
        zorder=0
    )

    ax.set_yticks(
        positions,
        conditions,
        fontsize=19
    )

    ax.set_ylim(2.45, -0.45)

    ax.set_xlabel(
        "(b) M2M100 minus NLLB (pp)",
        fontsize=20,
        labelpad=12
    )

    ax.grid(
        axis="x",
        color="#E3E6E8",
        linewidth=0.8
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=19,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.5
    )

    for ax in axes:
        ax.tick_params(
            axis="both",
            labelsize=18
        )

        ax.set_axisbelow(True)

        for spine in ax.spines.values():
            spine.set_linewidth(1)

    save(
        fig,
        folder,
        "03_05_english_source_comparison"
    )


def isolated_style(plot):
    @wraps(plot)
    def draw(*args):
        with plt.rc_context():
            plt.rcdefaults()
            plot(*args)
    return draw


@isolated_style
def square_effects(data, folder):
    models = [("qwen", "Qwen3 4B", "#2176AC"), ("gemma", "Gemma 3 4B", "#C95214"), ("llama", "Llama 3.1 8B", "#368D69")]
    tracks = [("aligned", "Released English", "o"), ("mt_nllb", "NLLB", "s")]
    metrics = ["effect_EL", "effect_LE", "effect_EE", "interaction"]
    main = data.query("language == 'bn' and control == 'main' and instruction == 'en' and shift == 0")
    main = main.set_index(["dataset", "track", "model", "metric"])
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],"font.size":8.5,"pdf.fonttype":42})
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 3.25), sharex=True)
    fig.subplots_adjust(left=.217,right=.985,bottom=.111,top=.835,hspace=.21)
    for ax, (dataset, title, n, groups) in zip(axes, [("belebele","Belebele",900,488),("xnli","IndicXNLI",2490,830)]):
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=1.5)
        ax.set_xlim(-22,51)
        ax.set_xticks(range(-20,51,10))
        ax.set_ylim(-.5,3.5)
        ax.set_yticks([3,2,1,0],["EL − LL","LE − LL","EE − LL","Interaction"])
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2, width=.5, pad=2, labelbottom=ax is axes[1], bottom=ax is axes[1])
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(.55)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e1e5e7",linewidth=.45)
        ax.axvline(0,color="#58616a",lw=.8)
        for y in [.5,1.5,2.5]:
            ax.axhline(y,color="#d6dcdf",lw=.5)
        for i, metric in enumerate(metrics):
            for j, (track, _, marker) in enumerate(tracks):
                for k, (model, _, color) in enumerate(models):
                    row = main.loc[(dataset,track,model,metric)]
                    low, value, high = row[["low","estimate","high"]]*100
                    if row.n != n or row.clusters != groups or not -22 < low <= value <= high < 51:
                        raise ValueError((dataset,track,model,metric))
                    y = 3-i + (.235 if j == 0 else -.235) + (1-k)*.145
                    ax.errorbar(value,y,xerr=[[value-low],[high-value]],fmt=marker,color=color,ms=2.35,mew=.48,capsize=.91,elinewidth=.82)
    axes[-1].set_xlabel("Accuracy difference (percentage points)",labelpad=1)
    colors = [Line2D([],[],lw=2.8,color=c,label=name) for _,name,c in models]
    shapes = [Line2D([],[],lw=0,marker=m,ms=4,color="#323940",label=name) for _,name,m in tracks]
    for handles, y in [(colors,1),(shapes,.949)]:
        fig.legend(handles=handles,ncol=len(handles),loc="upper center",bbox_to_anchor=(.5,y),frameon=False,fontsize=8.3,handlelength=1,handletextpad=.4,columnspacing=1.15,borderaxespad=0)
    save(fig, folder, "02_component_effects_square")


@isolated_style
def model_order_heatmap(data, folder):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.5})
    pairs = [("qwen", "gemma"), ("qwen", "llama"), ("gemma", "llama")]
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    columns = [("aligned", "LL", "LL"), ("aligned", "EE", "Released EE"), ("mt_nllb", "EE", "NLLB EE")]
    tasks = [("belebele", "Belebele", 900), ("xnli", "IndicXNLI", 2490)]
    palette = LinearSegmentedColormap.from_list("gap", ["#922f12", "#ed965e", "#f9f8f5", "#78bbce", "#103e68"], N=513)
    scale = Normalize(-30, 30)

    def comparison(dataset, count, track, condition, first, second):
        subset = data[
            (data.dataset == dataset) & (data.language == "bn") &
            (data.track == track) & (data.condition == condition) &
            (((data["first"] == first) & (data.second == second)) |
             ((data["first"] == second) & (data.second == first)))
        ]
        if len(subset) != 1 or subset.iloc[0].n != count:
            raise ValueError((dataset, track, condition, first, second))
        row = subset.iloc[0]
        factor = 100 if row["first"] == first else -100
        gap = factor * row.difference
        low, high = sorted([factor * row.low, factor * row.high])
        if not low <= gap <= high or abs(gap) > 30:
            raise ValueError((gap, low, high))
        return gap, low > 0 or high < 0

    fig = plt.figure(figsize=(3.25, 2.48))
    for index, (dataset, title, count) in enumerate(tasks):
        ax = fig.add_axes([.31, .57 - index * .38, .685, .30])
        ax.set(xlim=(0,3), ylim=(3,0))
        ax.axis("off")
        ax.text(-1.32, -.13, title, fontsize=9, weight="bold", va="bottom")
        for j, (track, condition, heading) in enumerate(columns):
            ax.text(j+.5, -.13, heading, ha="center", va="bottom", fontsize=8.3)
            for i, (a,b) in enumerate(pairs):
                if j == 0:
                    ax.text(-.06, i+.5, f"{a.title()} − {b.title()}", ha="right", va="center", fontsize=8.3)
                gap, marked = comparison(dataset, count, track, condition, a, b)
                label = f"{gap:+.1f}".replace("-", "−")

                ax.add_patch(Rectangle((j,i), 1, 1, fc=palette(scale(gap)), ec="white", lw=1.35))
                color = "white" if abs(gap) >= 22 else "#102032"
                ax.text(j+.5, i+.5, label, ha="center", va="center", color=color, fontsize=9)
                if marked:
                    ax.text(j+.86, i+.38, "*", ha="center", va="center", color=color, fontsize=9)
    bar = fig.add_axes([.328,.10,.637,.034])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=palette), cax=bar, orientation="horizontal", ticks=[-30,-15,0,15,30])
    cb.outline.set_visible(False)
    bar.tick_params(length=1.6, pad=1.5, labelsize=7.5)
    fig.text(.15,.094,"Gap (pp)",ha="center",va="center")
    save(fig, folder, "model_order_heatmap")


def render(tables, folder, font_dir):
    style(font_dir)
    scores = indexed(tables, "condition_scores", ["condition"])
    transitions = indexed(tables, "transitions", ["condition", "outcome"])
    accuracy(scores, folder)
    combined(transitions, read(tables, "audit_summary"), folder)
    plot_english_source_comparison(scores, read(tables, "translation_system_comparison"), folder)
    square_effects(read(tables, "effects"), folder)
    model_order_heatmap(read(tables, "model_comparisons"), folder)
