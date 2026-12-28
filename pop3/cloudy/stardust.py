"""

Execution functions for running Cloudy models. Handles MPI, config, aftermaths, etc.

"""

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from concurrent.futures import Future

    from rich.console import Console

    from ..utils import CloudyConfig
    from .commands import CloudyCommand

import subprocess
from concurrent.futures import FIRST_COMPLETED, wait
from itertools import islice
from pathlib import Path

import h5py
import healpy as hp
import numpy as np
import polars as pl
from mpi4py.futures import MPIPoolExecutor
from yt.config import ytcfg

from ..utils import (
    attach_log_file,
    detach_log_file,
    get_logger,
    instantiate_console,
    load_config,
    my_progress,
    parse_args,
)
from .cloudy_model import CloudyModel, CloudyResult
from .commands import SaveCmd
from .data_storage import create_output_file, write_ray, write_result
from .parsers import read_nomoto_table
from .ray_extraction import RayArrays, RayHomogeneous, create_cloudy_tasks
from .rays_to_commands import build_cloudy_cmds, build_star_cmds
from .seds import get_sed_command

logger = get_logger()


def run_stardust(
    star_name: str,
    star_age_myr: float,
    config: CloudyConfig,
    executor: MPIPoolExecutor,
    ledger: pl.DataFrame,
    yields: dict[str, float],
    console: Console,
    force: bool,
) -> tuple[Path, int]:
    """
    One run of the Stardust algorithm on a single star. Locates snapshot by matching age, casts rays,
    dispatches rays to workers, and makes the Cloudy models. Returns:

    - the output path
    - the number of successes
    """

    # preamble: set up logs, files, find the star
    def submit(model_input: ModelInput) -> Future[CloudyResult]:
        """
        Helper function to submit to the executor and also write the ray to the HDF5 depending on the config.
        """
        if config.misc.store_rays:
            write_ray(out, model_input=model_input)

        logger.debug(f"Submitting model {model_input.run_ID}")

        return executor.submit(run_ray, model_input, config)

    ytcfg["yt", "suppress_stream_logging"] = True  # stop the progress bars clashing
    star_pos, redshift, actual_age, snapshot = get_star(ledger=ledger, star_name=star_name, star_age_myr=star_age_myr)
    ray_length_kpc, from_ledger = get_ray_length(ledger=ledger, star_name=star_name, snapshot=snapshot, config=config)
    if from_ledger:
        config = config.update_physics_params(efrac_threshold=None)
    snap_path: Path = config.misc.snap_dir / snapshot / snapshot

    output_path = create_output_file(
        config=config,
        force=force,
        star_name=star_name,
        star_age_myr=actual_age,
        snapshot_path=snap_path,
        ray_length_kpc=ray_length_kpc,
    )

    logger.info(f"Outputs will be written to {output_path}")
    log_output_path = output_path.with_suffix(".log")

    # NOTE: from this point onwards logs go to the .log file
    hand = attach_log_file(log_output_path)

    logger.debug("Preparing common star commands.")
    sed_cmd = get_sed_command(config=config, star_age_myr=actual_age)
    star_cmds = build_star_cmds(config=config, redshift=redshift, sed_cmd=sed_cmd)

    # prepare sightlines -> turn into yt rays -> iterator which workers can take Cloudy tasks from
    n_rays = hp.nside2npix(config.star.n_side)

    if config.star.use_ledger_ray_length:
        logger.info(f"Running {n_rays:,} rays using the ledger-specified length.")
    else:
        logger.info(f"Running {n_rays:,} rays of length {config.star.ray_length_kpc} pkpc each.")
    logger.info(f"{config.physics.echo()}")

    model_inputs = (
        ModelInput(run_ID=run_id, ray=ray, yields=yields, star_cmds=star_cmds)
        for run_id, ray in enumerate(
            create_cloudy_tasks(
                snap_path=snap_path,
                star_pos_unitary=star_pos,
                ray_length_kpc=config.star.ray_length_kpc,
                homogeneous=config.physics.homogeneous,
                n_side=config.star.n_side,
            )
        )
    )
    successes = 0

    # main execution loop
    with (
        my_progress(
            console=console, spinner="weather"
        ) as progress,  # cloud emoji on the progress bar is rumoured to speed up cloudy
        h5py.File(output_path, "r+") as out,  # NOT "w" mode
    ):
        task_id = progress.add_task("Running Cloudy Models", total=n_rays)

        # tasks waiting to be collected by workers, start off with an initial batch
        max_rays_available = executor.num_workers + config.misc.spare_rays  # so workers are always busy
        first_batch = islice(model_inputs, max_rays_available)
        pending = {submit(model_input) for model_input in first_batch}
        logger.debug(f"Submitted {len(pending)} initial tasks.")

        # workers grab rays as rank 0 delivers them (create_cloudy_tasks() delivers an iterator)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)  # overwrite the pending set

            for future in done:
                result = future.result()
                progress.advance(task_id)

                if result.success:
                    msg = "Success!"
                    logger.info(f"Cloudy Model {result.run_id}: {msg}")
                else:
                    msg = f"Error: {result.fail_reason}"
                    logger.warning(f"Cloudy Model {result.run_id}: {msg}")
                logger.debug(f"     Stop Reason: {result.stop_reason}")

                write_result(out=out, result=result)

                if result.success:
                    successes += 1

                # stops when all tasks are consumed, otherwise replace the task in the pending batch
                if (next_input := next(model_inputs, None)) is not None:
                    pending.add(submit(next_input))

    # epilogue
    logger.info("All Cloudy Models Finished!")
    logger.info(f"{successes}/{n_rays} models succeeded.")
    if config.misc.cleanup_run_dirs:
        clean_model_dirs(output_dir=config.misc.output_dir, n_rays=n_rays)

    detach_log_file(hand)  # call this so the next run (if looping) doesn't start writing into this file

    return output_path, successes


class ModelInput(NamedTuple):
    """
    Little container for the inputs to a Cloudy model.

    - `ray` object
    - yields dict
    - star_cmds
    - run ID
    """

    ray: RayArrays | RayHomogeneous
    yields: dict[str, float]
    star_cmds: list[CloudyCommand]
    run_ID: int


def get_star(ledger: pl.DataFrame, star_name: str, star_age_myr: float) -> tuple[np.ndarray, float, float, str]:
    """
    Uses the config and the ledger to find the requested star. Returns:

    - pos: the star's position in unitary units
    - the redshift of the located snapshot
    - the matched age
    - the snapshot name
    """
    logger.info(f"Finding star {star_name} in the snapshot where its age is closest to {star_age_myr} Myr")

    target = pl.DataFrame({"label": [star_name], "target_age_myr": [star_age_myr]}).sort(
        "target_age_myr"
    )  # both dfs must be sorted by the on key in join_asof()

    star_rows = (
        ledger.select("label", "age_myr", "snapshot", "redshift", "positions_unitary", "is_alive")
        .filter((pl.col("label") == star_name) & pl.col("is_alive"))  # make sure we select the star and it is alive
        .sort("age_myr")  # see above comment
    )

    # find the star in the ledger and get its properties as a dict
    closest = (
        target.join_asof(
            star_rows,
            left_on=pl.col("target_age_myr"),
            right_on=pl.col("age_myr"),
            strategy="nearest",
        )
        .with_columns((pl.col("age_myr") - pl.col("target_age_myr")).alias("offset_myr"))
        .row(0, named=True)
    )

    matched_age = closest["age_myr"]
    offset = closest["offset_myr"]
    pos = np.asarray(closest["positions_unitary"], dtype=np.float64)
    redshift = closest["redshift"]
    snapshot = closest["snapshot"]

    logger.info(f"Found star {closest['label']} in snapshot {snapshot} at redshift {redshift:.3f}")
    logger.info(f"  Position (unitary units): {pos}")
    logger.info(f"  Age in this snapshot: {matched_age:.3f} Myr, {offset:.3f} Myr from input")

    return pos, redshift, matched_age, snapshot


def run_ray(
    model_input: ModelInput,
    config: CloudyConfig,
) -> CloudyResult:
    """
    Worker function. Takes the `ModelInput` namedtuple, makes a `CloudyModel`, then runs Cloudy and
    returns its results.
    """
    # turn the ray object and config into commands for the .in file
    cmds = build_cloudy_cmds(
        ray=model_input.ray,
        yields=model_input.yields,
        star_cmds=model_input.star_cmds,
        config=config,
    )
    save_cmd = SaveCmd(
        run_id=model_input.run_ID,
        overview=config.misc.store_overview,
        continuum=config.misc.store_continuum,
        linelist=config.physics.linelist_path if config.misc.store_lines else None,
    )

    # instantiate the CloudyModel object then call its methods to run a Cloudy pipeline
    model = CloudyModel(
        config=config,
        in_commands=cmds,
        save_command=save_cmd,
    )
    # since we're running 768 models (or more) we want to handle a couple errors
    try:
        model.prepare()
        model.execute()
        return model.package_data()  # will return a Cloudy error
    except subprocess.TimeoutExpired:
        return CloudyResult.err(run_id=model_input.run_ID, fail_reason="timeout")
    except OSError as error:
        return CloudyResult.err(run_id=model_input.run_ID, fail_reason=f"io: {error}")


def clean_model_dirs(output_dir: Path, n_rays: int) -> None:
    """
    Goes into every directory which is number-only, cleans out their files, then unlinks
    the directory.
    """
    logger.info(f"Clearing up model working directories in {output_dir}")

    successes = 0
    for run_id in range(n_rays):
        model_dir = output_dir / str(run_id)
        if not model_dir.is_dir():
            logger.warning(f"{model_dir} does not exist.")
            continue

        for run_file in model_dir.iterdir():
            run_file.unlink()  # severs symlinks but the original files live on

        model_dir.rmdir()
        successes += 1

    logger.info(f"Successfully cleaned up {successes:,} directories!")


def get_targets(config: CloudyConfig, ledger: pl.DataFrame, console: Console) -> dict[str, list[float]]:
    """
    Processes the config target list into a dict keyed by star name with a corresponding list of ages.

    Performs consistency checks so the run doesn't get aborted by a spelling error halfway through, and auto-capitalises
    the star name to match the ledger.
    """
    raw_targets = config.star.targets
    targets: dict[str, list[float]] = {}

    # expand "all" shorthand to all ages for that star
    for star_name, ages in raw_targets.items():
        star_name = star_name.upper()  # take care of case errors
        if "all" in ages:
            ages = ledger.filter((pl.col("label") == star_name) & pl.col("is_alive")).sort("age_myr")["age_myr"]

        ages = list(ages)

        targets[star_name] = ages

    # star name misspellings
    known_labels = set(ledger["label"].unique())
    unknown = [name for name in targets if name not in known_labels]
    if any(unknown):
        raise ValueError(f"Names {','.join(unknown)} are unrecognised.")

    # targets with no ages (if this happens something has gone very wrong)
    empty_stars = [name for name, ages in targets.items() if not ages]
    if empty_stars:
        raise ValueError(f"No target ages found for: {', '.join(empty_stars)}")

    # if "all" didn't override properly or was misspelt (or some other strangeness)
    if any(isinstance(age, str) for ages in targets.values() for age in ages):
        raise ValueError("String found in targets list after processing. You maybe misspelt the all override.")

    # single run override
    if config.star.use_first_star:
        first_star, first_ages = next(iter(targets.items()))
        return {first_star: first_ages[:1]}

    console.log({name: "Ages (Myr): " + ", ".join(f"{age:.3f}" for age in ages) for name, ages in targets.items()})

    return targets


def get_ray_length(ledger: pl.DataFrame, star_name: str, snapshot: str, config: CloudyConfig) -> tuple[float, bool]:
    """
    Resolves the requested ray length by checking whether a cached value exists in the ledger if requested, and if
    not, falling back to the specified ray_length_kpc in the config. Returns this value and a bool indicating whether
    the ledger value was used (`True` if it was).
    """
    if not config.star.use_ledger_ray_length:
        return config.star.ray_length_kpc, False

    ray_length = (
        ledger.filter((pl.col("label") == star_name) & (pl.col("snapshot") == snapshot))
        .get_column("ray_length_kpc")
        .item()
    )

    if ray_length is None or np.isnan(ray_length):
        logger.warning(
            f"Ledger value for {star_name} in {snapshot} is NaN, using fixed length {config.star.ray_length_kpc}"
        )
        return config.star.ray_length_kpc, False

    ray_length = max(ray_length, 10.0e-3)  # avoid crash on nascent HII region
    logger.debug(f"Ray length for {star_name} in {snapshot}: {ray_length:.3f} kpc")

    return ray_length, True


if __name__ == "__main__":
    # set up logging, read inputs, find the star
    args = parse_args()
    console = instantiate_console()
    config = load_config(args=args)
    c_config = config.cloudy
    nomoto_yields = read_nomoto_table(nomoto_path=c_config.physics.yield_path)
    ledger = pl.read_parquet(config.stars.ledger_path)

    # config consistency check
    if c_config.star.use_ledger_ray_length and "ray_length_kpc" not in ledger.columns:
        raise ValueError(f"The provided ledger ({config.stars.ledger_path}) does not have the ray length column.")

    targets = get_targets(c_config, ledger, console)

    with MPIPoolExecutor() as executor:
        for star_name, ages in targets.items():
            for star_age_myr in ages:
                run_stardust(
                    star_name=star_name,
                    star_age_myr=star_age_myr,
                    config=c_config,
                    executor=executor,
                    ledger=ledger,
                    yields=nomoto_yields,
                    console=console,
                    force=args.force,
                )
