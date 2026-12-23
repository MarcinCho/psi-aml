"""
plots.py — zestawienie pomiarów protokołów i wykresy z plików CSV w katalogu wyników.

Tworzy psi_grid_summary.csv, fig_scaling_m.png, fig_scaling_n_t.png i fig_detection.png.
"""
import matplotlib
import pandas as pd

from results import results_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (po wyborze trybu bez okien)

LABELS = {"symmetric": "protokół symetryczny", "leader": "protokół liderowy",
          "ecdh_2p": "ECDH-PSI (2 strony)"}
COLORS = {"symmetric": "tab:blue", "leader": "tab:orange", "ecdh_2p": "tab:green"}


def summarise_grid(grid):
    grid["comm_mb"] = (grid.bytes_sent + grid.bytes_recv) / 1e6
    return (grid.groupby(["protocol", "axis", "n", "m", "t"])
            .agg(time_mean=("time_total_s", "mean"), time_std=("time_total_s", "std"),
                 comm_mb_mean=("comm_mb", "mean"), precision_min=("precision", "min"),
                 recall_min=("recall", "min"), leaked_sum=("leaked_subthreshold", "sum"),
                 reps=("repeat", "count"))
            .round(5).reset_index())


def new_figure():
    return plt.subplots(1, 2, figsize=(11, 4.2))


def finish(figure, axes, path):
    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def plot_time(ax, summary, axis, protocol):
    points = summary[(summary.axis == axis) & (summary.protocol == protocol)].sort_values(axis)
    ax.errorbar(points[axis], points.time_mean, yerr=points.time_std, marker="o", capsize=3,
                label=LABELS[protocol], color=COLORS[protocol])
    ax.set_ylabel("czas całkowity [s]")


def plot_list_size(summary, path):
    figure, (time_ax, comm_ax) = axes = new_figure()
    for protocol in LABELS:
        plot_time(time_ax, summary, "m", protocol)
        points = summary[(summary.axis == "m") & (summary.protocol == protocol)].sort_values("m")
        comm_ax.plot(points.m, points.comm_mb_mean, marker="s", label=LABELS[protocol],
                     color=COLORS[protocol])
    comm_ax.set_ylabel("komunikacja [MB]")
    for ax in axes[1]:
        ax.set_xlabel("długość listy m")
    finish(figure, axes[1], path)


def plot_parties_and_threshold(summary, path):
    figure, axes = new_figure()
    for ax, axis, label in zip(axes, ("n", "t"), ("liczba stron n (m=5000, t=2)",
                                                  "próg t (m=5000, n=5)")):
        for protocol in ("symmetric", "leader"):
            plot_time(ax, summary, axis, protocol)
        ax.set_xlabel(label)
    finish(figure, axes, path)


def plot_detection(detection, path):
    figure, (local_ax, split_ax) = axes = new_figure()
    local = detection[detection.perspective == "local"].set_index("anchors")
    for anchors, shift, label, color in ((0, -0.18, "bez kotwic", "tab:gray"),
                                         (1, 0.18, "z kotwicami PSI", "tab:blue")):
        values = local.loc[anchors, ["precision_mean", "recall_mean", "f1_mean"]]
        local_ax.bar([i + shift for i in range(3)], values, width=0.36, label=label, color=color)
    local_ax.set_xticks(range(3), ["precyzja", "pełność", "F1"])
    local_ax.set_title("Perspektywa lokalna, podział czasowy")

    without = detection[(detection.perspective == "global") & (detection.anchors == 0)]
    f1 = without.set_index("split").f1_mean
    split_ax.bar(["podział losowy", "podział czasowy"], [f1["random"], f1["temporal"]],
                 color=["tab:red", "tab:green"], width=0.5)
    split_ax.set_title("F1 w perspektywie globalnej, bez kotwic")
    for ax in axes[1]:
        ax.set_ylim(0, 1)
    finish(figure, axes[1], path)


def main():
    folder = results_dir()
    summary = summarise_grid(pd.read_csv(folder / "psi_grid.csv"))
    summary.to_csv(folder / "psi_grid_summary.csv", index=False)
    plot_list_size(summary, folder / "fig_scaling_m.png")
    plot_parties_and_threshold(summary, folder / "fig_scaling_n_t.png")
    plot_detection(pd.read_csv(folder / "detection_summary.csv"), folder / "fig_detection.png")


if __name__ == "__main__":
    main()
