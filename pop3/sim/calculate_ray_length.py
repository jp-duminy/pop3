"""

This script appends a ray length (in kpc) to the ledger for the requested star(s) across its snapshots.
It does so by casting the config-specified number of rays to the star in each snapshot, using the existing
ledger, then:

- Take efrac along the ray, where we consider ionised to be efrac > 10**-2
- At fixed radii, compute the percentage of rays which are ionised
- Find the first point at which x% of the rays are no longer ionised
- Consider this to be the size of the HII region

The slim filaments of the high-redshift cosmic web weave through the HII region, meaning a fixed efrac stop
criterion will stop rays which hit a filament early. I'm going to test this strat out and see if it recovers
a sensible result, and if so, this is good enough.

"""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from yt.data_objects.selection_objects.ray import YTRay
    from yt.data_objects.static_output import Dataset

    from ..utils import CloudyStarConfig

import healpy as hp
import numpy as np
import polars as pl
import yt
from mpi4py.futures import MPIPoolExecutor
from unyt import unyt_array
from yt.config import ytcfg

from ..cloudy.ray_extraction import generate_ray_coordinates
from ..utils import (
    get_logger,
    instantiate_console,
    load_config,
    my_progress,
    parse_args,
)
from .pop3_ledger import select_stars

FIELDS: dict[str, tuple[tuple[str, str], str]] = {
    "h_density": (("gas", "H_nuclei_density"), "cm**-3"),
    "electron_density": (("gas", "El_number_density"), "cm**-3"),
}  # makes for a rather eyesore type annotation but this is ok

# stop yt from spamming the terminal
yt.set_log_level("critical")
ytcfg["yt", "suppress_stream_logging"] = True

logger = get_logger()


def check_ray(
    ds: Dataset,
    centre: unyt_array,
    radius: unyt_array,
    endpoint: unyt_array,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Casts a single ray and returns the `depth` and `efrac` along that ray.
    """
    ray: YTRay = ds.ray(centre, endpoint)
    preload_fields = [*[field[0] for field in FIELDS.values()]]
    ray.get_data(preload_fields)

    ray_t = ray["t"]
    ray_dts = ray["dts"]
    ray_sort = np.argsort(ray_t, stable=True)  # depth-order of ray

    ray_t: unyt_array = ray_t[ray_sort]
    ray_dts: unyt_array = ray_dts[ray_sort]

    ends: unyt_array = ((ray_t + ray_dts)[1:] * radius).to("kpc").d
    e_dens = ray[FIELDS["electron_density"][0]][ray_sort][1:].to(FIELDS["electron_density"][1])
    h_dens = ray[FIELDS["h_density"][0]][ray_sort][1:].to(FIELDS["h_density"][1])

    efrac = (e_dens / h_dens).d

    return ends, efrac


def find_boundary(
    depths: list[np.ndarray],
    efracs: list[np.ndarray],
    depth_grid: np.ndarray,
    efrac_threshold: float = 0.01,
    percentile: float = 0.95,
    save_path: Path | None = None,
) -> float:
    """
    Using all of the rays in `depths` and `efracs`, finds the first distance on `depth_grid` where
    `percentile` of rays are neutral.
    """
    n_rays = len(depths)
    ray_threshold = (1.0 - percentile) * n_rays
    ionised = np.zeros(shape=(n_rays, len(depth_grid)), dtype=np.bool)

    for ray_idx, (depth, efrac) in enumerate(zip(depths, efracs, strict=True)):
        cell_idx = np.searchsorted(depth, depth_grid)
        ionised[ray_idx] = efrac[cell_idx] > efrac_threshold

    if save_path is not None:
        np.save(file=save_path, arr=ionised)
        logger.info(f"Wrote ray ionisation information to {save_path}")

    n_ionised = np.sum(ionised, axis=0)
    below_threshold = n_ionised < ray_threshold

    if not np.any(below_threshold):
        logger.warning("Failed to calculate a ray length.")
        return np.nan

    crossing_idx = np.argmax(n_ionised < ray_threshold)  # returns first occurence when multiple Trues
    crossing_point = depth_grid[crossing_idx]

    return crossing_point


def compute_hii_region_size(
    snap_path: Path, star_name: str, star_pos_unitary: np.ndarray, config: CloudyStarConfig
) -> float:
    """
    Worker function. Calculates a global ray length (in kpc) to be appended to the ledger.
    """
    save_path = config.hii_info_dir / f"{star_name}_{snap_path.stem}.npy" if config.save_hii_info else None

    ds: Dataset = yt.load(snap_path)
    centre = ds.arr(star_pos_unitary, "unitary")
    radius = ds.quan(config.hii_ray_length_kpc, "kpc").to("unitary")

    logger.info(f"Generating {hp.nside2npix(config.hii_n_side)} rays.")
    coords = generate_ray_coordinates(centre=centre, radius=radius, n_side=config.hii_n_side)
    depths: list[np.ndarray] = []
    efracs: list[np.ndarray] = []

    for endpoint in coords.T:
        depth, efrac = check_ray(ds=ds, centre=centre, radius=radius, endpoint=endpoint)
        depths.append(depth)
        efracs.append(efrac)

    depth_grid = np.arange(0.0, config.hii_ray_length_kpc, 0.25e-3)  # 0.25 pc grid is ~ sim resolution

    ray_length_kpc = find_boundary(
        depths=depths,
        efracs=efracs,
        depth_grid=depth_grid,
        efrac_threshold=config.hii_efrac_threshold,
        percentile=config.hii_percentile,
        save_path=save_path,
    )

    logger.info(f"Star {star_name} in {snap_path.stem}: {ray_length_kpc:.3f} kpc")

    return ray_length_kpc


if __name__ == "__main__":
    # preamble
    console = instantiate_console()
    args = parse_args()
    config = load_config(args)
    ledger = pl.read_parquet(config.stars.ledger_path)
    requested_stars = list(config.cloudy.star.targets.keys())
    ray_config = config.cloudy.star
    n_rays = hp.nside2npix(ray_config.hii_n_side)

    # prevent massive pain
    if ray_config.save_hii_info and ray_config.hii_info_dir is None:
        raise ValueError("If you want to save the HII region info you must specify a directory.")

    # prevent massive pain #2
    if ray_config.save_hii_info:
        ray_config.hii_info_dir.mkdir(parents=True, exist_ok=True)

    rays_path = config.stars.ledger_path.with_stem("pop3_ledger_with_rays")  # don't overwrite the ledger

    # main()
    with MPIPoolExecutor() as executor, my_progress(console) as progress:
        # the expression I wrote 4 months ago clutches up and means we don't need to loop over stars
        tasks = ledger.pipe(select_stars, requested_stars).filter(pl.col("is_alive")).sort("label", "age_myr")
        task_args = (
            (config.cloudy.misc.snap_dir / snapshot / snapshot, label, np.asarray(position), ray_config)
            for label, snapshot, position in tasks.select("label", "snapshot", "positions_unitary").iter_rows()
        )

        ray_lengths: list[float] = []

        task_id = progress.add_task(f"Computing ray lengths for {','.join(requested_stars)}", total=tasks.height)
        for ray_length in executor.starmap(compute_hii_region_size, task_args):
            ray_lengths.append(ray_length)
            progress.advance(task_id)

        keys = ["label", "snapshot"]
        results = tasks.select(keys).with_columns(pl.Series("ray_length_kpc", ray_lengths, dtype=pl.Float64))

        if rays_path.exists():
            previous = pl.read_parquet(rays_path).select(*keys, "ray_length_kpc")
            ledger = ledger.join(previous, on=keys, how="left")
        else:
            ledger = ledger.with_columns(pl.lit(None, dtype=pl.Float64).alias("ray_length_kpc"))

        ledger = ledger.update(results, on=keys)
        ledger.write_parquet(rays_path)

        n_succeeded = np.nansum(~np.isnan(np.asarray(ray_lengths)))

        logger.info("Completed all rays!")
        logger.info(f"{n_succeeded:,}/{len(ray_lengths):,} succeeded.")
