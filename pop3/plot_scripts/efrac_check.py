"""

Plots efrac against depthj for both yt and Cloudy models as a self-consistency check: is
the HII region Cloudy solves for consistent with the simulation?

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from matplotlib.axes import Axes
    from rich.console import Console
    from yt.data_objects.static_output import Dataset

from pathlib import Path

import healpy as hp
import numpy as np
import polars as pl
import yt
from astropy import units as u
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import AxesGrid
from yt.utilities.math_utils import ortho_find

from pop3 import OutputCatalogue

from ..utils import instantiate_console, load_config, parse_args
from .plotting import figure_size


def plot_quantiles(
    ax: Axes,
    efrac: np.ndarray,
    depth: np.ndarray,
    coverage: np.ndarray,
    label: str,
    step: float = 0.01,
    alpha_scale: float = 1.0,
) -> None:
    """
    Takes in stacked, aligned arrays of efrac and a log_depth grid and plots them on `ax`.
    """
    # quantiles away from the median in steps of step
    n_bands = int(np.round(0.5 / step))  # np.round returns float even if rounded to integer
    offsets = np.linspace(step, 0.5, n_bands)
    levels = np.concatenate(([0.5], 0.5 - offsets, 0.5 + offsets))
    quantiles = np.nanquantile(
        efrac, levels, weights=coverage, method="inverted_cdf", axis=0
    )  # comes out in input order
    median_efrac = quantiles[0]
    lower_quantiles = quantiles[1 : n_bands + 1]
    upper_quantiles = quantiles[n_bands + 1 :]

    plot_alpha = 2.0 * alpha_scale * step

    (median_line,) = ax.plot(depth, median_efrac, alpha=0.9, label=label)
    band_colour = median_line.get_color()

    for lo, hi in zip(lower_quantiles, upper_quantiles, strict=True):
        ax.fill_between(depth, lo, hi, linewidth=0, alpha=plot_alpha, color=band_colour)


def bin_average(
    values: np.ndarray,
    segment_edges: np.ndarray,
    grid_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For a cell/zone, which has a piecewise profile, take the length-weighted average across bins.
    """
    # align the global depth array to the ray segments
    clipped_edges = np.minimum(grid_edges, segment_edges[-1])
    cumulative = np.zeros_like(segment_edges, dtype=np.float64)
    cumulative[1:] = np.cumsum(values * np.diff(segment_edges))

    # interpolate the cumulative segment profile onto the shared grid
    cdf = np.interp(clipped_edges, segment_edges, cumulative)
    coverage_length = np.diff(clipped_edges)
    bin_vals = np.full_like(coverage_length, np.nan)
    np.divide(np.diff(cdf), coverage_length, out=bin_vals, where=coverage_length > 0)
    coverage = coverage_length / np.diff(grid_edges)

    return bin_vals, coverage


def build_ray_matrices(
    ray_profiles: Iterable[tuple[np.ndarray, np.ndarray]],
    grid_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Takes in the profiles and builds the efrac and coverage matrices.
    """
    binned_rays = [bin_average(values, segment_edges, grid_edges) for values, segment_edges in ray_profiles]
    efrac_matrix, coverage_matrix = (np.vstack(rays) for rays in zip(*binned_rays, strict=True))

    return efrac_matrix, coverage_matrix


def yt_ray_profiles(cat: OutputCatalogue) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Yields the efrac, segment_edge arrays for each YT ray in the catalogue
    """
    ray_df = cat.read_rays(["electron_density", "h_density", "depth", "path_length"]).with_columns(
        (pl.col("electron_density") / pl.col("h_density")).alias("efrac"),
        (pl.col("depth") + pl.col("path_length") / 2).alias("edges"),
    )

    for ray in ray_df.partition_by("run_id", maintain_order=True):
        efrac = (ray["efrac"]).to_numpy()
        segment_edges = np.concatenate(([0.0], ray["edges"].to_numpy()))

        yield efrac, segment_edges


def cloudy_ray_profiles(cat: OutputCatalogue) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Yields (efrac, segment_edges) for each successful ray from the Cloudy overview data.
    """
    ovr_df = cat.read_overview(["hden", "eden"]).with_columns(
        (pl.col("eden") / pl.col("hden")).alias("efrac"),
    )

    for ovr in ovr_df.partition_by("run_id", maintain_order=True):
        efrac = (ovr["efrac"]).to_numpy()
        segment_edges = np.concatenate(([0.0], ovr["depth_input"].to_numpy()))

        yield efrac, segment_edges


def find_clumpiest_ray(cat: OutputCatalogue) -> tuple[int, int]:
    """
    Finds the yt ray with the most clumpiness by the number of times it crosses the efrac threshold.
    """
    ray_df = cat.read_rays(["electron_density", "h_density"], drop_failed=False)
    crossings = (
        ray_df.with_columns(((pl.col("electron_density") / pl.col("h_density")) > 0.01).cast(pl.Int8).alias("above"))
        .group_by("run_id", maintain_order=True)
        .agg(pl.col("above").diff().abs().sum().alias("n_crossings"))
        .sort("n_crossings", descending=True)
    )
    run_id, n_crossings = crossings.row(0)

    return run_id, n_crossings


def plot_ray_slices(cat: OutputCatalogue, ledger: pl.DataFrame, run_id: int, out_dir: Path) -> None:
    """
    Makes two slice plots orthogonal to the normal vector in the ray's outward direction
    """
    star_pos = np.asarray(
        ledger.filter((pl.col("label") == cat.star) & (pl.col("snapshot") == cat.snapshot_path.name))[
            "positions_unitary"
        ][0],
        dtype=np.float64,
    )
    ds: Dataset = yt.load(cat.snapshot_path)

    n_side = hp.npix2nside(int(cat._metadata["n_rays"]))
    theta, phi = hp.pix2ang(n_side, run_id)
    ray_dir = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    ray_dir, norm_a, norm_b = ortho_find(ray_dir)

    fields = [("gas", "H_p1_fraction"), ("gas", "temperature"), ("gas", "H_nuclei_density")]
    centre = ds.arr(star_pos, "unitary")
    width = ds.quan(2.0 * cat.ray_length_kpc, "kpc")  # rectangular plot
    sp = ds.sphere(centre, ds.quan(cat.ray_length_kpc, "kpc"))

    for index, normal in enumerate((norm_a, norm_b)):
        slc = yt.SlicePlot(ds, normal, fields, center=centre, width=width, north_vector=ray_dir, data_source=sp)
        slc.annotate_line((0.5, 0.5), (0.5, 1.0), coord_system="axis", color="white")

        fig = plt.figure(figsize=figure_size(504, subplots=(1, 3), aspect_ratio=1.0))
        grid = AxesGrid(
            fig, 111, nrows_ncols=(1, 3), axes_pad=0.05, cbar_mode="each", cbar_location="top", cbar_pad="2%"
        )
        for panel, field in enumerate(fields):
            plot = slc.plots[field]
            plot.figure, plot.axes, plot.cax = fig, grid[panel].axes, grid.cbar_axes[panel]
        slc.render()

        fig.savefig(out_dir / f"{cat.star}_{cat.star_age_myr:.3f}Myr_ray{run_id}_{index}.pdf")
        plt.close(fig)


def plot_efrac_comparison(catalogues: list[Path], min_depth: u.Quantity, out_dir: Path, console: Console) -> None:
    """
    Efrac plotting routine driver.
    """
    ray_length = OutputCatalogue(catalogues[0]).ray_length_kpc * u.kpc + 0.3 * u.kpc  # assuming same for all
    grid_edges = np.geomspace(min_depth.to_value("cm"), ray_length.to_value("cm"), 1501)
    depth_centres = (np.sqrt(grid_edges[:-1] * grid_edges[1:]) * u.cm).to_value("pc")

    for cat_path in catalogues:
        cat = OutputCatalogue(cat_path)
        fig, ax = plt.subplots(figsize=figure_size(width_pt=504))

        profile_labels = {"yt": yt_ray_profiles(cat), "Cloudy": cloudy_ray_profiles(cat)}
        for label, profiles in profile_labels.items():
            efrac_matrix, coverage_matrix = build_ray_matrices(profiles, grid_edges)
            plot_quantiles(ax, efrac=efrac_matrix, depth=depth_centres, coverage=coverage_matrix, label=label)

        ax.axhline(0.01, linestyle="--", alpha=0.7, color="black", label="Threshold")
        ax.set_yscale("log")
        ax.set_xscale("log")

        match cat.star_age_myr:
            case _ if cat.star_age_myr < 0.5:
                continue

            case _ if cat.star_age_myr < 2.5:
                ax.set_xlim((5.75 * u.pc).to_value("pc"), None)

            case _:
                ax.set_xlim((105 * u.pc).to_value("pc"), None)

        ax.set(xlabel=r"$D \, \mathrm{[pc]}$", ylabel="efrac", title=f"{cat.star} at {cat.star_age_myr:.3f} Myr")
        ax.legend()
        out_path = out_dir / f"{cat_path.stem}.pdf"
        fig.savefig(out_path)
        console.log(f"Saved {out_path}")
        plt.close(fig)
        cat.close()


if __name__ == "__main__":
    MPLSTYLE = Path.home() / "classic.mplstyle"
    plt.style.use(MPLSTYLE)
    console = instantiate_console()
    config = load_config()
    ledger = pl.read_parquet(config.stars.ledger_path)
    args = parse_args()

    efrac_dir = config.cloudy.misc.output_dir
    catalogues = list(efrac_dir.glob("POP3*.h5"))
    console.log([c.name for c in catalogues])

    min_depth = 0.5 * u.pc
    plot_efrac_comparison(catalogues, min_depth, out_dir=Path("./"), console=console)

    console.log("Finished all efrac plots.")

    for cat_path in catalogues:
        cat = OutputCatalogue(cat_path)
        run_id, n_crossings = find_clumpiest_ray(cat)
        plot_ray_slices(cat, ledger, run_id, out_dir=Path("./"))
        console.log(f"Saved {cat.star} ray plot")
        cat.close()

    console.log("Finished all ray plots.")
