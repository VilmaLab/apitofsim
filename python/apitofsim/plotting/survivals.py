def _survival_rows(db, er_id, structure_names=False):
    label = (
        "coalesce(cluster_structure_name, cluster_common_name)"
        if structure_names
        else "cluster_common_name"
    )
    return db.db.execute(
        f"select {label}, survival_rate from experiment_cluster_report where experiment_run_id = ?",
        [er_id],
    ).fetchall()


def get_joint_survivals(db, er_id):
    return dict(_survival_rows(db, er_id))


def plot_survival(db, er_id, *, structure_names=False):
    """Plot each cluster separately, optionally labelling it by its constituent structure."""
    rows = _survival_rows(db, er_id, structure_names)
    return make_survival_plot([name for name, _ in rows], [value for _, value in rows])


def make_survival_plot(cluster_names, values):
    try:
        import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
    except ImportError:
        raise ImportError("Plotting requires holoviews and matplotlib; please install")
    import numpy as np

    # Bar positions
    x = np.arange(len(cluster_names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create bars
    ax.bar(
        x,
        values,
        width,
        edgecolor="none",
    )

    # Customize axes
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Survival Probability", fontsize=12)
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_xticklabels(cluster_names)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])

    # Add horizontal gridlines only
    ax.yaxis.grid(True, linestyle="-", alpha=0.7, color="gray")
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    # Style spines
    ax.spines["left"].set_color("gray")
    ax.spines["right"].set_color("gray")
    ax.spines["top"].set_color("gray")
    ax.spines["bottom"].set_color("gray")

    # Legend in upper right
    fig.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="gray")
    fig.tight_layout()
    return fig
