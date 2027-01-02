"""

Minor utilities.

"""

import argparse
import logging
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, get_type_hints

import yt
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn
from yaml import safe_load

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config(args: argparse.Namespace | None = None) -> Pop3Config:
    """
    Loads the config from args.config, and applies any requested overrides.
    """
    if args is not None:
        config = Pop3Config.from_yaml(args.config)
        if args.stars is not None:  # use replace to override frozen dataclass
            config = replace(config, stars=replace(config.stars, process_stars=tuple(args.stars)))
    else:
        config = Pop3Config.from_yaml(DEFAULT_CONFIG_PATH)

    return config


@dataclass(frozen=True, slots=True)
class Pop3Config:
    """
    Contains nested dataclasses each with a set of parameters:

    - CloudyConfig
    - PlotConfig
    - StarConfig
    - SphereConfig
    """

    cloudy: CloudyConfig
    plots: PlotConfig
    stars: StarConfig
    spheres: SphereConfig

    @classmethod
    def from_yaml(cls, config_path: Path) -> Pop3Config:

        with open(config_path) as f:
            raw: dict = safe_load(f)

        # make the star list a tuple so it is also immutable
        raw["stars"]["process_stars"] = tuple(raw["stars"].get("process_stars") or ())

        config = Pop3Config(
            cloudy=CloudyConfig.from_dict(raw["cloudy"]),
            plots=_build_config(PlotConfig, raw["plots"]),
            stars=_build_config(StarConfig, raw["stars"]),
            spheres=_build_config(SphereConfig, raw["spheres"]),
        )

        return config


@dataclass(frozen=True, slots=True)
class CloudyConfig:
    """
    Contains the three Cloudy-related configs.

    - physics: `CloudyPhysicsConfig`
    - target: `CloudyStarConfig`
    - misc: `CloudyMiscConfig`
    """

    physics: CloudyPhysicsConfig
    star: CloudyStarConfig
    misc: CloudyMiscConfig

    @classmethod
    def from_dict(cls, raw: dict[str, dict[str, Any]]) -> CloudyConfig:
        """
        Converts the YAML nested dictionary into a `CloudyConfig` object.
        """
        # targets in the YAML file is a dict keyed by star name of a list of ages
        yaml_targets: dict[str, list] = raw["sim"]["targets"]
        # make the star list a tuple so it is also immutable
        targets = {star: tuple(ages) for star, ages in yaml_targets.items()}

        config = cls(
            physics=_build_config(CloudyPhysicsConfig, raw["physics"]),
            star=_build_config(CloudyStarConfig, raw["sim"] | {"targets": targets}),
            misc=_build_config(CloudyMiscConfig, raw["misc"]),
        )

        return config

    def update_physics_params(self, **changes: Any) -> CloudyConfig:
        """
        Updates the physics section (`CloudyPhysicsConfig`) with any specified keywork arguments.
        Returns a new `CloudyConfig`.
        """
        return replace(self, physics=replace(self.physics, **changes))


@dataclass(frozen=True, slots=True)
class CloudyPhysicsConfig:
    """
    Physics-related parameters for a specific `CloudyModel` run.

    Default notes:


    - use_cosmic_rays = True, for numerical stability
    - efrac_threshold = 0.01, per Fergus/Nakajima
    - density_tolerance = 1.0e-5, Hazy default
    - stop temperature = 4000K, Hazy default
    - max_zones = 1,400, Hazy default
    - n_iterations = None, one calculation
    """

    linelist_path: Path
    yield_path: Path
    sed_type: str
    closed_geometry: bool = False
    use_cosmic_rays: bool = True
    efrac_threshold: float | None = 0.01  # fergus' choice
    stop_temperature: float = 4000
    no_stop_temperature: bool = False
    max_zones: int = 1400
    density_tolerance: float = 1.0e-5
    n_iterations: int | None = None
    iterate_to_convergence: bool = False
    homogeneous: bool = False

    def echo(self) -> str:
        """
        Returns a string of relevant physics parameters.
        """
        first_line = "Physics Parameters:"
        body = "\n".join(f"     {field.name} = {getattr(self, field.name)}" for field in fields(self))
        output = first_line + "\n" + body

        return output


@dataclass(frozen=True, slots=True)
class CloudyStarConfig:
    """
    Parameters relating to the star ray extraction.

    Default notes:

    - ray_length_kpc = 1.0, for quick checks
    - n_side = 8 -> 768 rays, same as Enzo
    """

    targets: dict[str, tuple[float | str, ...]]
    ray_length_kpc: float = 1.0
    n_side: int = 8  # enzo's choice
    use_first_star: bool = False  # lazy option
    use_ledger_ray_length: bool = False

    hii_ray_length_kpc: float = 10.0
    hii_n_side: int = 12
    save_hii_info: bool = False
    hii_info_dir: Path = None
    hii_percentile: float = 0.95
    hii_efrac_threshold: float = 0.01


@dataclass(frozen=True, slots=True)
class CloudyMiscConfig:
    """
    Directories, filepaths, what to store, etc. for `CloudyModel`.
    """

    snap_dir: Path
    cloudy_src_dir: Path
    output_dir: Path
    plot_dir: Path
    spare_rays: int
    timeout_s: float
    sed_dir: Path
    larkin_260_path: Path
    larkin_40_path: Path
    schaerer_dir: Path
    nakajima_path: Path
    cleanup_run_dirs: bool = False
    store_overview: bool = True
    store_continuum: bool = True
    store_lines: bool = True
    store_rays: bool = True

    def __post_init__(self) -> None:

        if not isinstance(self.spare_rays, int):
            raise ValueError("spare_rays in the misc section needs to be an int.")


@dataclass(frozen=True, slots=True)
class PlotConfig:
    """
    Contains all plot and film params.
    """

    profile_plot_dir: Path
    film_dir: Path
    proj_dir: Path
    frame_dir: Path
    napari_dir: Path
    napari_frame_dir: Path
    axis: str = "x"
    framerate: int = 60
    frame_width: float = 1.5  # kpc
    post_death: float = 125.0  # Myr
    boxsize_kpc: float = 5.0
    resolution: int = 512
    do_all_ages: bool = False
    add_hii_region: bool = False
    save_box_gif: bool = False
    interactive_view: bool = True
    frame_delay_ms: float = 25.0
    angular_resolution_deg: float = 1.0


@dataclass(frozen=True, slots=True)
class StarConfig:
    """
    Contains star-specific parameters.
    """

    ledger_path: Path
    process_stars: tuple[str, ...]
    max_metallicity: float = 1.0e-4


@dataclass(frozen=True, slots=True)
class SphereConfig:
    """
    Contains parameters for instantiating spheres and post-processing them.
    """

    sp_dir: Path
    data_dir: Path
    sp_radius: float = 1.0
    sp_radius_unit: str = "kpc"


def parse_args() -> argparse.Namespace:
    """
    Parses common arguments which override their equivalent values in the config.

    - config: config path
    - stars: unseparated list of stars e.g. POP3-240, POP3-379
    - force: overwrites existing outputs
    """
    parser = argparse.ArgumentParser(
        prog="POP3",
        description="Routine commands for interfacing with the Pop2Prime simulation.",
        suggest_on_error=True,
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config YAML file.",
    )
    parser.add_argument("-s", "--stars", nargs="+", default=None, help="Stars to process (overrides config).")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrites existing outputs.")

    return parser.parse_args()


class FontWeightFilter(logging.Filter):
    """
    For filtering findfont complaints about the mplstyle.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("findfont: Failed to find font weight")


def instantiate_console() -> Console:
    """
    Instantiates the terminal UI with parallel-aware rich. Returns a `Console` object.
    """
    yt.set_log_level("error")

    try:  # route output to tty so progress bars and live output appears
        console = Console(file=open("/dev/tty", "w"), force_terminal=True)
    except OSError:  # in case that file doesn't exist
        console = Console(force_terminal=True)

    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False, level=logging.INFO)],  # INFO for console
    )
    # stop findfont from complaining
    logging.getLogger("matplotlib.font_manager").addFilter(FontWeightFilter())
    logging.getLogger("pop3").setLevel(logging.DEBUG)  # DEBUG for log files

    return console


def attach_log_file(log_path: Path) -> logging.FileHandler:
    """
    Attaches a `FileHandler` to the logger so it can route messages to a .log file. Logs everything to DEBUG mode.

    TODO: if for whatever reason going below DEBUG mode, change this
    """
    handler = logging.FileHandler(log_path, mode="w")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s"))
    logging.getLogger("pop3").addHandler(handler)

    return handler


def detach_log_file(handler: logging.Handler) -> None:
    """
    Stops outputting to a log file so a new process can make its own one.
    """
    get_logger().removeHandler(handler)
    handler.close()


def get_logger() -> logging.Logger:
    """
    Get the pop3 logger.
    """
    return logging.getLogger("pop3")


def my_progress(console: Console, spinner: str = "earth") -> Progress:
    """
    Modified rich progress bar.
    """
    return Progress(
        SpinnerColumn(spinner_name=spinner),
        *Progress.get_default_columns(),
        TimeElapsedColumn(),
        console=console,
    )


def _build_config[ConfigT](config_cls: type[ConfigT], section: dict[str, Any]) -> ConfigT:
    """
    Builds a config dataclass by converting anything declared as a `Path` accordingly (the YAML returns
    strings).
    """
    type_hints = get_type_hints(config_cls)

    converted = {
        key: Path(value).expanduser() if type_hints.get(key) is Path and value is not None else value
        for key, value in section.items()
    }

    return config_cls(**converted)
