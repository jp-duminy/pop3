"""

Script for extracting cube(s) from the snapshot per the config for visualisation with the napari package.
The yt (napari) docs led me to use arbitrary_grid but this is extremely slow so creates a covering grid of
voxels using the config params for rendering. Can't render on cuillin.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from yt.data_objects.static_output import Dataset
from pathlib import Path

import numpy as np
import polars as pl
import yt
from mpi4py.futures import MPIPoolExecutor
from yt.config import ytcfg

from ..cloudy.stardust import get_star, get_targets
from ..utils import instantiate_console, load_config, my_progress
from .pop3_ledger import add_metallicity3

# stop yt from spamming the terminal
yt.set_log_level("critical")
ytcfg["yt", "suppress_stream_logging"] = True


def save_cube(
    snapshot: Path,
    star_position: np.ndarray,
    label: str,
    side_length: float,
    output_path: Path,
    resolution: int = 256,
) -> None:
    """
    Centres on the star in the snapshot and saves the cube to disc.
    """
    ds: Dataset = yt.load(snapshot)
    add_metallicity3(ds)
    radius = ds.quan(side_length, "kpc")
    centre = ds.arr(star_position, "unitary")

    # figure out the requested resolution
    default_width = (ds.domain_width / ds.domain_dimensions).to("kpc")[0]
    requested_width = 2 * radius / resolution

    # amr halves cell size so level L = default_width / 2**L
    # therefore for requested width, L = log2(default_width / requested_width)
    requested_level = int(np.log2(default_width / requested_width))
    voxel = default_width / ds.refine_by**requested_level
    n_cells = int(np.ceil(2 * radius / voxel))
    grid = ds.covering_grid(requested_level, left_edge=centre - radius, dims=(n_cells,) * 3)

    grid.get_data([("gas", "H_nuclei_density"), ("gas", "El_number_density"), ("gas", "metallicity3")])

    h_dens = grid["gas", "H_nuclei_density"].to("cm**-3").d
    efrac = grid["gas", "El_number_density"].to("cm**-3").d / h_dens
    metallicity = grid["gas", "metallicity3"].to("Zsun").d

    np.savez_compressed(
        output_path,
        h_dens=h_dens.astype(np.float32),
        efrac=efrac.astype(np.float32),
        metallicity=metallicity.astype(np.float32),
        voxel_kpc=voxel.d,
        label=label,
    )


if __name__ == "__main__":
    config = load_config()
    console = instantiate_console()
    ledger = pl.read_parquet(config.stars.ledger_path)

    targets = get_targets(config=config.cloudy, ledger=ledger, console=console)
    side_length = config.plots.boxsize_kpc / 2
    console.log(f"Side length: {side_length:.2f} kpc")

    tasks: list[tuple[Path, np.ndarray, str, float, Path, int]] = []

    for star, ages in targets.items():
        for age in ages:
            pos, redshift, matched_age, snapshot = get_star(ledger=ledger, star_name=star, star_age_myr=age)
            snap_path = config.cloudy.misc.snap_dir / snapshot / snapshot
            output_path = config.plots.napari_dir / f"{star}_{matched_age:.3f}Myr_napari.npz"
            label = f"{star} ({matched_age:.2f} Myr, z = {redshift:.3f})"
            tasks.append((snap_path, pos, label, side_length, output_path, config.plots.resolution))

    with MPIPoolExecutor() as executor, my_progress(console) as progress:
        task_id = progress.add_task("Making datacubes", total=len(tasks))
        for _ in executor.starmap(save_cube, tasks):
            progress.advance(task_id)
