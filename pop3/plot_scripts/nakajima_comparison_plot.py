"""

For comparing models to the Nakajima+2022 paper figures.

"""

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap, Normalize
    from matplotlib.figure import Figure

    from ..cloudy.lines import Line

import colorcet  # noqa: F401
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle

from pop3 import OutputCatalogue

from ..cloudy.lines import LineList, compute_equivalent_width
from ..utils import instantiate_console, load_config

LINELIST = LineList()

CIV_HEII_LABEL = r"$(\mathrm{C\,IV}\,1549 + \mathrm{C\,III]}\,1909)\,/\,\mathrm{He\,II}\,1640$"
CIV_HBETA_LABEL = r"$(\mathrm{C\,IV}\,1549 + \mathrm{C\,III]}\,1909)\,/\,\mathrm{H}\beta$"
HEII_HBETA_LABEL = r"$\mathrm{He\,II}\,1640\,/\,\mathrm{H}\beta$"
EW_HEII_LABEL = r"$\mathrm{EW(He\,II}\,1640)\ [\mathrm{\AA}]$"

HEII_EW = f"ew_{LINELIST.HeII_1640.cloudy_label}"

NAKAJIMA_COLOURS: dict[str, str] = {
    "PopIII_sal1-100": "tab:blue",
    "PopIII_sal1-500": "tab:green",
    "PopIII_sal50-500": "tab:orange",
}
MARKERS: dict[str, str] = {
    "POP3-240": "^",
    "POP3-379": "o",
}


CIV_CIII = pl.col(LINELIST.CIV_1549.cloudy_label) + pl.col(LINELIST.CIII_1909.cloudy_label)
HEII = pl.col(LINELIST.HeII_1640.cloudy_label)
HBETA = pl.col(LINELIST.H_beta.cloudy_label)

NAKAJIMA_LINES: list[pl.Expr] = [
    (CIV_CIII / HBETA).alias("civ_ciii_hbeta"),
    (CIV_CIII / HEII).alias("civ_ciii_heii"),
    (HEII / HBETA).alias("heii_hbeta"),
]


def read_nakajima_table(nakajima_path: Path) -> pl.DataFrame:
    """
    Loads the .dat table and parses it into a dataframe.
    """
    labels = [
        "population",
        "gas density (log(nH))",
        "gas metallicity (absolute)",
        "ionisation (log(U))",
        "EW HeII",
        "CIV 1549 (doublet)",
        "HeII 1640",
        "OIII 1665",
        "CIII 1909",
    ]
    df = pl.read_csv(nakajima_path, separator=" ", comment_prefix="#", new_columns=labels).with_columns(
        (pl.col("CIV 1549 (doublet)") + pl.col("CIII 1909")).alias("civ_ciii_hbeta"),
        ((pl.col("CIV 1549 (doublet)") + pl.col("CIII 1909")) / pl.col("HeII 1640")).alias("civ_ciii_heii"),
    )

    return df


def draw_nakajima(ax: Axes, nakajima: pl.DataFrame, x_column: str, y_column: str) -> None:
    """
    Draw the Nakajima+2022 models on `ax`.
    """
    for (population,), group in nakajima.partition_by("population", as_dict=True).items():
        ax.scatter(
            group[x_column],
            group[y_column],
            marker="s",
            s=10,
            color=NAKAJIMA_COLOURS[population],
            label=f"Nakajima+2022 {population}",
        )


def draw_models(
    ax: Axes,
    frame: pl.DataFrame,
    x_column: str,
    y_column: str,
    age_norm: Normalize,
    age_cmap: Colormap,
    z_norm: Normalize,
    z_cmap: Colormap,
) -> None:
    """
    Loops over models and annotates them onto the figure.
    """
    for (star,), star_frame in frame.partition_by("star", as_dict=True).items():
        marker = MARKERS[star]
        left = MarkerStyle(marker, fillstyle="left")
        right = MarkerStyle(marker, fillstyle="right")

        ax.scatter(
            star_frame[x_column],
            star_frame[y_column],
            s=7,
            c=star_frame["zsun_col"],
            cmap=z_cmap,
            norm=z_norm,
            marker=left,
            edgecolors="0.2",
            linewidths=0.3,
        )

        ax.scatter(
            star_frame[x_column],
            star_frame[y_column],
            s=7,
            c=star_frame["star_age_myr"],
            cmap=age_cmap,
            norm=age_norm,
            marker=right,
            edgecolors="0.2",
            linewidths=0.3,
        )


def make_nakajima_figure(my_frame: pl.DataFrame, nakajima: pl.DataFrame, output_path: Path) -> None:
    """
    Makes a Nakajima comparison figure.
    """

    # norms (continuous one for z, discretised one for age)
    z_norm = LogNorm(vmin=my_frame["zsun_col"].min(), vmax=my_frame["zsun_col"].max())
    age_bins = np.arange(0.0, 4.25, 0.25)  # slightly overshoots the 3.86Myr stellar age but that's ok
    age_cmap = ListedColormap(plt.get_cmap("cet_CET_L12")(np.linspace(1.0, 0.3, len(age_bins) - 1)))
    age_norm = BoundaryNorm(age_bins, ncolors=len(age_bins) - 1, clip=True)

    # colourmaps (perceptually uniform blue and green with opposing dark ends)
    z_cmap = plt.get_cmap("cet_CET_L8")
    age_cmap = ListedColormap(plt.get_cmap("Greens")(np.linspace(0.3, 1.0, len(age_bins) - 1)))

    mosaic = [
        ["civ"],
        ["ew"],
    ]

    fig, axes = plt.subplot_mosaic(mosaic=mosaic)
    fig: Figure
    axes: dict[str, Axes]

    draw_nakajima(axes["civ"], nakajima, x_column="civ_ciii_heii", y_column="civ_ciii_hbeta")
    draw_models(axes["civ"], my_frame, "civ_ciii_heii", "civ_ciii_hbeta", age_norm, age_cmap, z_norm, z_cmap)
    axes["civ"].set(xscale="log", yscale="log", xlabel=CIV_HEII_LABEL, ylabel=CIV_HBETA_LABEL)

    draw_nakajima(axes["ew"], nakajima, x_column="HeII 1640", y_column="EW HeII")
    draw_models(axes["ew"], my_frame, "heii_hbeta", HEII_EW, age_norm, age_cmap, z_norm, z_cmap)
    axes["ew"].set(xscale="log", yscale="log", xlabel=HEII_HBETA_LABEL, ylabel=EW_HEII_LABEL)

    handles, _ = axes["civ"].get_legend_handles_labels()
    star_handles = [
        Line2D([], [], marker=marker, linestyle="", color="grey", label=star) for star, marker in MARKERS.items()
    ]
    axes["civ"].legend(handles=handles + star_handles)

    fig.colorbar(
        ScalarMappable(norm=z_norm, cmap=z_cmap),
        ax=list(axes.values()),
        label=r"$\langle Z \rangle_{\rm col} / Z_\odot$",
    )
    fig.colorbar(
        ScalarMappable(norm=age_norm, cmap=age_cmap), ax=list(axes.values()), ticks=age_bins, label="Age [Myr]"
    )
    fig.suptitle("Left is Z, right is age")
    fig.savefig(output_path / "nakajima_comparison.pdf")


def concatenate_catalogue_dataframes(lines: list[Line], cat_dir: Path) -> pl.DataFrame:
    """
    Globs snaps in a catalogue directory and concatenates all of them into a big dataframe.
    """
    frames: list[pl.DataFrame] = []
    stars = ["POP3-144", "POP3-240", "POP3-379"]

    for star_name in stars:
        catalogues = cat_dir.glob(f"{star_name}*.h5")
        for fname in catalogues:
            cat = OutputCatalogue(fname)
            cat_lines = cat.read_lines()
            continuum = cat.read_continuum()["combined_line_subtracted"].to_numpy()

            ew_series = [
                pl.Series(
                    f"ew_{line.cloudy_label}",
                    compute_equivalent_width(
                        cat_lines[line.cloudy_label].to_numpy(),
                        continuum,
                        cat.continuum_wavelengths,
                        line,
                    ),
                )
                for line in lines
            ]

            z_col = cat.get_z_col(in_solar=True)[cat.successes]
            catalogue_frame = cat_lines.with_columns(
                pl.lit(star_name).alias("star"),
                pl.lit(cat.star_age_myr).alias("star_age_myr"),
                pl.Series("zsun_col", z_col),
                *ew_series,
            )

            cat.close()

            frames.append(catalogue_frame)

    all_cats = pl.concat(frames).with_columns(NAKAJIMA_LINES)

    return all_cats


if __name__ == "__main__":
    MNRAS_STYLE = Path.home() / "mnras.mplstyle"
    plt.style.use(MNRAS_STYLE)

    parser = argparse.ArgumentParser(description="Quick comparison plot maker for Nakajima+2022")
    parser.add_argument("output", type=Path, default=Path("./"), help="Figure save dir (leave blank for none)")

    console = instantiate_console()
    config = load_config()

    nakajima = read_nakajima_table(nakajima_path=config.cloudy.misc.nakajima_path)
    my_frame = concatenate_catalogue_dataframes(
        cat_dir=config.cloudy.misc.output_dir, lines=[LINELIST.H_beta, LINELIST.HeII_1640]
    )
    my_frame = my_frame.filter(pl.col("star") != "POP3-144")

    make_nakajima_figure(my_frame=my_frame, nakajima=nakajima, output_path=parser.parse_args().output)
