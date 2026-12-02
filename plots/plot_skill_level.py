# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "scikit-learn",
#     "pandas",
#     "matplotlib",
#     "seaborn",
#     "tyro",
# ]
# ///
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from matplotlib.gridspec import GridSpec
from tyro.extras import SubcommandApp
from typing import Literal
import numpy as np
from sklearn.isotonic import IsotonicRegression


app = SubcommandApp()


@app.command
def many(
    data: str = "./data_skill_level.csv",
    font_size: int = 17,
    plot: Literal["line", "box"] = "box",
    select: list[str] = [],
):
    df = pd.read_csv(data)

    if len(select) > 0:
        df = df[df["sampling_method"].isin(select)]

    plt.rcParams.update({"font.size": font_size})

    df["return_A"] = df["return_A"] - df["return_B"]

    if plot == "box":
        sns.boxplot(
            data=df,
            x="skill_level",
            y="return_A",
            hue="model_B",
            palette=sns.color_palette("tab10"),
        )
    elif plot == "line":
        sns.lineplot(
            data=df,
            x="skill_level",
            y="return_A",
            errorbar="sd",
            hue="sims_B",
        )

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Skill level")
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylabel("Opponent's return")
    plt.axhline(y=0, color="tab:gray", linestyle="dashed")

    plt.show()


@app.command
def fit_curve(
    data: str = "./data_skill_level.csv",
    font_size: int = 15,
):
    df = pd.read_csv(data)
    df = df.loc[df["sims_B"] == 8].copy()
    df["return_A"] -= df["return_B"]

    # Get median return at each skill level
    medians = df.groupby("skill_level")["return_A"].median().sort_index()

    x = medians.index.to_numpy(dtype=float)
    y = medians.to_numpy(dtype=float)

    # Fit a monotonic decreasing curve
    y_fit = IsotonicRegression(increasing=False).fit_transform(x, y)

    print("skill_knots =", x.tolist())
    print("return_knots =", y_fit.tolist())

    plt.rcParams.update({"font.size": font_size})

    sns.boxplot(
        data=df,
        x="skill_level",
        y="return_A",
        order=medians.index,  # hue="sims_B"
    )

    ax = plt.gca()
    ax.plot(np.arange(len(x)), y_fit, color="red", marker="o")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Skill level")
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_ylabel("Opponent's return")
    ax.axhline(y=0, color="tab:gray", linestyle="dashed")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    app.cli()
