"""Consistent report styling."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def style() -> None:
    sns.set_theme(
        style="whitegrid",
        palette=["#107d81", "#e07842"],
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": "#193553",
        },
    )


def save(name: str) -> None:
    plt.tight_layout(pad=1.6)
    plt.savefig(f"reports/figures/{name}.png", dpi=160, bbox_inches="tight")
    plt.close()
