import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tyro
from pathlib import Path
from typing import Optional
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from plots.style import apply_style


def main(
    data: Path = Path("./plots/data/data_sims.csv"),
    font_size: int = 16,
    save: Optional[Path] = None,
):
    df = pd.read_csv(data)

    # df = df.loc[df["sampling_method"] == "temperature"].copy()
    # df.to_csv("plots/data_sims_n9.csv")

    df["score_A"] = df["return_A"] - df["return_B"]

    # print(df[df["sims_B"] == 1])

    apply_style()

    plt.rcParams.update({"font.size": font_size})

    _fig = plt.figure()
    ax = plt.gca()

    sns.lineplot(
        data=df,
        x="sims_B",
        y="score_A",
        errorbar="ci",
        ax=ax,
    )
    # add the dots
    line_color = ax.lines[0].get_color()
    sns.lineplot(
        data=df,
        x="sims_B",
        y="score_A",
        errorbar=None,
        color=line_color,
        marker="o",
        markersize=8,
        ax=ax,
    )

    ax.set_ylabel("Opponent's return", fontsize=font_size)
    ax.set_xlabel("MCTS simulations", fontsize=font_size)

    plt.tight_layout()

    if save is not None:
        plt.savefig(save)

    plt.show()


if __name__ == "__main__":
    tyro.cli(main)
