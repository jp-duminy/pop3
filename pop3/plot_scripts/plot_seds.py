"""

Little script for plotting the incident SEDs (doing ZAMS for now)

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

import argparse
from pathlib import Path

from matplotlib import pyplot as plt

from pop3 import OutputCatalogue

from ..utils import instantiate_console
from .jwst import IONISING_BANDS, get_nircam_limits


def compare_seds(sed_1: Path, sed_2: Path, out_path: Path, title: str) -> None:
    """
    Makes an SED comparison plot from two runs.
    """
    fig, ax = plt.subplots()
    zoom_ax = ax.inset_axes([0.425, 0.05, 0.3, 0.3])  # zoom box (placed this by eye)

    for sed_path in [sed_1, sed_2]:
        cat = OutputCatalogue(sed_path)
        sed_arr = cat.sed
        wavelengths = cat.continuum_wavelengths

        ax.loglog(wavelengths, sed_arr, label=f"{cat.sed_type}, {cat.star_age_myr:.3f} Myr", zorder=1)
        zoom_ax.loglog(wavelengths, sed_arr)
        cat.close()

    limits = get_nircam_limits(redshift=6.625, unit="AA")  # lap1b redshift off the top of my head
    ax.axvspan(*limits, alpha=0.1, color="green", label="NIRCam LAP1-B, z = 6.625")

    ax.set(
        xlabel=r"Wavelength $\mathrm{[\AA]}$",
        ylabel=r"$\lambda L_{\lambda} \, \mathrm{[erg \, s^{-1}]}$",
        title=title,
        ylim=(1e31, None),
        xlim=(91.0, 2.5e4),
    )
    zoom_ax.set(xlim=(215, 1200.0), ylim=(5e37, 3e39))  # just before HeII which is ~227.9
    zoom_ax.tick_params(which="both", labelbottom=False, labelleft=False)  # turn off annoying tick markers
    ax.indicate_inset_zoom(zoom_ax, edgecolor="black")  # this looks sick

    for label, value in IONISING_BANDS.items():
        zoom_ax.axvline(value, label=label, linestyle="--", color="black", alpha=0.3)
        zoom_ax.text(
            value,
            1.02,
            label,
            transform=zoom_ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize="x-small",
        )

    ax.legend()
    fig.savefig(out_path)


def parse_plot_args() -> argparse.Namespace:
    """
    Parses the catalogue path and optional output path.
    """
    parser = argparse.ArgumentParser(description="Quick comparison plot maker for two SED files.")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("./"), help="Figure save dir (leave blank for current)"
    )

    return parser.parse_args()


if __name__ == "__main__":
    MNRAS_STYLE = Path.home() / "mnras.mplstyle"
    plt.style.use(MNRAS_STYLE)

    args = parse_plot_args()
    console = instantiate_console()

    console.log("Plotting SED comparisons.")

    data_dir = Path.home() / "mphys" / "data" / "cloudy_outputs"
    schaerer_mid = data_dir / "schaerer-40" / "POP3-240_2.378Myr.h5"
    schaerer_zams = data_dir / "schaerer-40" / "POP3-240_0.128Myr.h5"
    larkin_zams = data_dir / "larkin-40" / "test_sed" / "POP3-240_2.378Myr.h5"

    schaerer_path = args.output / "schaerer_comparison.pdf"
    compare_seds(schaerer_mid, schaerer_zams, schaerer_path, "Effect of Age on Schaerer SED")
    console.log(f"Wrote Schaerer comparison to {schaerer_path}")

    zams_path = args.output / "zams_comparison.pdf"
    compare_seds(schaerer_zams, larkin_zams, zams_path, "ZAMS SED Comparison")
    console.log(f"Wrote ZAMS comparison to {zams_path}")

    comparison_path = args.output / "age_comparison.pdf"
    compare_seds(schaerer_mid, larkin_zams, comparison_path, "Aged Schaerer SED vs ZAMS Larkin")
    console.log(f"Wrote middle-age Schaerer/ZAMS Larkin comparison to {comparison_path}")
