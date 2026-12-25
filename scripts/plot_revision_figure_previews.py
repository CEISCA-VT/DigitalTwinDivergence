"""Render compact Results-section previews from frozen evidence."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 180,
    })


def source_and_task(out):
    source = pd.read_csv(ROOT / "evidence/revision_snapshot/results/gnss_ablation_exact/source_per_recording.csv")
    source = source.groupby(["sequence", "mode"], as_index=False).rmse_m.mean()
    pivot = source.pivot(index="sequence", columns="mode", values="rmse_m").sort_index()
    recovery = pd.read_csv(ROOT / "evidence/revision_task_snapshot/task_screening_planning_final/recovery.csv")
    recovery = recovery[recovery.policy.eq("buffered_alert")].set_index("sequence").loc[pivot.index]
    conditions = ["degraded", "practical", "ideal"]
    matrix = recovery[conditions].astype(int).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(pivot))
    for idx in range(len(pivot)):
        axes[0].plot([pivot.gnss_free.iloc[idx], pivot.gnss_aided.iloc[idx]], [idx, idx], color="#b9c5cb", lw=1.3)
    axes[0].scatter(pivot.gnss_free, y, color="#b3464b", marker="o", label="GNSS-free", zorder=3)
    axes[0].scatter(pivot.gnss_aided, y, color="#197e6b", marker="s", label="GNSS-aided", zorder=3)
    axes[0].set_yticks(y, pivot.index)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Source position RMSE (m)")
    axes[0].set_title("(a) Source quality", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.02))
    axes[0].grid(axis="x", alpha=.2)
    colors = ListedColormap(["#f1d2d0", "#c7e9dc"])
    axes[1].imshow(matrix, aspect="auto", cmap=colors, vmin=0, vmax=1)
    axes[1].set_yticks(y, pivot.index)
    axes[1].set_xticks(range(3), ["2 Hz / 200 ms", "5 Hz / 50 ms", "10 Hz / 0 ms"])
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_title("(b) GNSS-aided buffered task", loc="left", fontweight="bold")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[1].text(j, i, "Pass" if matrix[i, j] else "Fail", ha="center", va="center", fontsize=8)
    axes[1].set_xticks(np.arange(-.5, 3, 1), minor=True)
    axes[1].set_yticks(np.arange(-.5, 10, 1), minor=True)
    axes[1].grid(which="minor", color="white", lw=2)
    axes[1].tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(out / "source_and_task_preview.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 3.45))
    no_gnss = pivot.index.isin(["parking01", "parking02"])
    for idx in y[~no_gnss]:
        ax.plot([pivot.gnss_free.iloc[idx], pivot.gnss_aided.iloc[idx]], [idx, idx],
                color="#b9c5cb", lw=1.3, zorder=1)
    ax.scatter(pivot.gnss_free[~no_gnss], y[~no_gnss], color="#b3464b", marker="o", s=42,
               label="GNSS-free", zorder=3)
    ax.scatter(pivot.gnss_aided[~no_gnss], y[~no_gnss], color="#197e6b", marker="s", s=42,
               label="GNSS-aided", zorder=3)
    ax.scatter(pivot.gnss_free[no_gnss], y[no_gnss], color="#788996", marker="D", s=36,
               label="No GNSS updates", zorder=3)
    ax.set_yticks(y, pivot.index, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Source position RMSE (m)", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", alpha=.2)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.18),
              fontsize=6.6, handletextpad=.3, columnspacing=.8)
    fig.subplots_adjust(left=.31, right=.98, top=.98, bottom=.25)
    fig.savefig(out / "figure_3a_source_quality.png", bbox_inches="tight")
    plt.close(fig)

    task = pd.read_csv(ROOT / "evidence/revision_task_snapshot/entry_task_criteria_warning_region/per_recording.csv")
    task = task[task.policy.eq("buffered_alert")].set_index(["sequence", "source", "condition"]).outcome
    task_columns = [(source, condition) for source in ["gnss_free", "gnss_aided"] for condition in conditions]
    task_matrix = np.array([[int(task.loc[(sequence, source, condition)] == "pass")
                             for source, condition in task_columns] for sequence in pivot.index])
    fig, ax = plt.subplots(figsize=(8.1, 4.3))
    ax.imshow(task_matrix, aspect="auto", cmap=colors, vmin=0, vmax=1)
    ax.set_yticks(y, pivot.index)
    ax.set_xticks(range(6), ["2 Hz", "5 Hz", "10 Hz"] * 2)
    ax.text(1, -1.0, "GNSS-free", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(4, -1.0, "GNSS-aided", ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_title("(b) Buffered work-area task", loc="left", fontweight="bold", pad=38)
    for i in range(task_matrix.shape[0]):
        for j in range(task_matrix.shape[1]):
            ax.text(j, i, "Pass" if task_matrix[i, j] else "Fail",
                    ha="center", va="center", fontsize=9)
    ax.axvline(2.5, color="#384b56", lw=1.5)
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    fig.savefig(out / "figure_3b_task_outcomes.png", bbox_inches="tight")
    plt.close(fig)


def network(out):
    data = pd.read_csv(ROOT / "results/revision_matched_network_100ms_final/summary.csv")
    data = data[data.service.eq("local_1s")]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for policy, label, color, marker in [
        ("fixed_5hz", "Fixed 5 Hz", "#197e6b", "o"),
        ("fixed_10hz", "Fixed 10 Hz", "#b3464b", "s"),
    ]:
        part = data[data.policy.eq(policy)].sort_values("load")
        ax.plot(part.load * 100, part.mean_joint, marker=marker, color=color, lw=2, label=label)
    ax.set(xlabel="Offered background load (% of link capacity)", ylabel="Mean joint satisfaction", ylim=(0.35, 0.77))
    ax.set_xticks([0, 60, 85])
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    ax.set_title("Shared-link simulation, local 1-s service", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "network_preview.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for policy, label, color, marker in [
        ("fixed_5hz", "5 Hz", "#197e6b", "o"),
        ("fixed_10hz", "10 Hz", "#b3464b", "s"),
    ]:
        part = data[data.policy.eq(policy)].sort_values("load")
        ax.plot(part.load * 100, part.mean_joint, marker=marker, color=color,
                lw=1.6, markersize=5, label=label)
    ax.set_xlabel("Background load (% of capacity)", fontsize=8)
    ax.set_ylabel("Mean joint satisfaction", fontsize=8)
    ax.set_xticks([0, 60, 85])
    ax.set_ylim(.37, .77)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    fig.subplots_adjust(left=.2, right=.98, top=.96, bottom=.22)
    fig.savefig(out / "figure_5_shared_link.png", bbox_inches="tight")
    plt.close(fig)


def delivery_recovery(out):
    data = pd.read_csv(ROOT / "evidence/revision_task_snapshot/task_screening_planning_final/recovery.csv")
    data = data[data.policy.eq("buffered_alert")].sort_values("sequence")
    columns = ["degraded", "practical", "ideal"]
    matrix = data[columns].astype(int).to_numpy()
    fig, ax = plt.subplots(figsize=(3.5, 3.35))
    ax.imshow(matrix, aspect="auto", cmap=ListedColormap(["#f1d2d0", "#c7e9dc"]), vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(data)), data.sequence, fontsize=7.5)
    ax.set_xticks(range(3), ["Degraded", "Practical", "Ideal"], fontsize=7.5)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, "Pass" if matrix[i, j] else "Fail", ha="center", va="center", fontsize=7.5)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(data), 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.subplots_adjust(left=.31, right=.99, top=.98, bottom=.12)
    fig.savefig(out / "figure_4_delivery_recovery.png", bbox_inches="tight")
    plt.close(fig)


def euroc(out):
    data = pd.read_csv(ROOT / "evidence/revision_snapshot/results/euroc_openvins_evidence/per_flight_metrics.csv")
    data = data[data.query_mode.eq("asynchronous") & data.reference_shift_ms.eq(0)]
    flights = ["V1_01_easy", "V1_02_medium", "V1_03_difficult", "V2_01_easy", "V2_02_medium", "V2_03_difficult"]
    services = ["local_1s", "local_5s", "global_pose"]
    conditions = ["degraded", "practical", "ideal"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    cmap = ListedColormap(["#f1d2d0", "#c7e9dc"])
    for ax, condition in zip(axes, conditions):
        part = data[data.condition.eq(condition)]
        lookup = part.set_index(["flight", "service"]).aggregate_outcome
        matrix = np.array([[int(lookup.loc[(f, s)] == "qualified") for s in services] for f in flights])
        ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(3), ["Local 1 s", "Local 5 s", "Global pose"], rotation=30, ha="right")
        ax.set_yticks(range(6), flights)
        ax.set_title(f"{condition.capitalize()} ({matrix.sum()}/18)", fontweight="bold")
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.legend(handles=[Patch(color="#c7e9dc", label="Qualified"), Patch(color="#f1d2d0", label="Unqualified")], loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(bottom=.27, wspace=.12)
    fig.savefig(out / "euroc_preview.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    source_and_task(args.output)
    delivery_recovery(args.output)
    network(args.output)
    euroc(args.output)


if __name__ == "__main__":
    main()
