"""

(not for cuillin) quick napari loader.

This runs on my laptop so the visualisation packages are not module level.

This endeavour did spiral slightly out of control when trying to add labels which brought in a lot
of matplotlib, including things like setting the figure dimensions directly with the lower level API
and trying to stack datacubes from multiple pop3 ages into a single mp4. So I wrote everything but I had
to get Claude to do a minor refactor to produce the make_multiple_spinnies() function after I ended up
in a pile of matplotlib/napari technical debt. Quite a lot of values are hardcoded as I did them by eye
in the GUI/after making lots of mp4s and gifs, and putting them in the PlotConfig would bloat that dataclass.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.image import AxesImage
    from napari.layers import Image

import argparse
import subprocess
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter

from ..utils import instantiate_console, load_config
from .create_star_film import assemble_film

# axis labels & cmaps
NAMES: dict[str, str] = {
    "h_dens": r"$\log_{10}\, n_{\rm H}$ [cm$^{-3}$]",
    "efrac": r"$n_{\rm e^{-}} / n_{\rm H}$",
    "metallicity": r"$\log_{10}\, Z$ [Z$_{\odot}$]",
}
CMAPS: dict[str, str] = {"h_dens": "magma", "efrac": "turbo", "metallicity": "viridis"}

# immense mpl hassle for hershey
DPI = 200
MPLSTYLE = Path.home() / "classic.mplstyle"
FONT_DIR = Path("/home/jpduminy/.local/share/fonts/hershey/")
for path in FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(path)
style = matplotlib.rc_params_from_file(MPLSTYLE, use_default_template=False)
FONTS = {key: value for key, value in style.items() if key.startswith(("font.", "mathtext.")) or "weight" in key}


def load_cube(cube_path: Path) -> tuple[dict[str, np.ndarray], float, str]:
    """
    Loads the .npz datacube. Returns:

    - fields: 3D arrays for each layer
    - voxel_kpc
    - star label
    """
    with np.load(cube_path) as cube:
        fields = {name: cube[name] for name in NAMES if name in cube}
        voxel_kpc = float(cube["voxel_kpc"]) if "voxel_kpc" in cube else boxsize_kpc / fields["h_dens"].shape[0]
        star_label: str = cube["label"].item()

    fields["h_dens"] = np.log10(fields["h_dens"])
    if "metallicity" in fields:
        # same as britton's star film with the 1e-8 floor
        fields["metallicity"] = np.log10(np.maximum(fields["metallicity"], 1e-8))

    return fields, voxel_kpc, star_label


def get_limits(cube_paths: list[Path]) -> dict[str, tuple[float, float]]:
    """
    Helper for a global colourbar. Finds the min/max across ages to set vmin/vmax.
    """
    limits: dict[str, tuple[float, float]] = {}
    for cube_path in cube_paths:
        fields, _, _ = load_cube(cube_path)
        for name, values in fields.items():
            lo, hi = limits.get(name, (np.inf, -np.inf))  # guard
            limits[name] = (min(lo, values.min()), max(hi, values.max()))
    return limits


def get_layers(viewer: napari.Viewer) -> list[Image]:
    """
    Helper for ignoring the HII region overlay when getting the layers.
    """
    return [layer for layer in viewer.layers if layer.name in NAMES.values()]


def setup_viewer(
    cube_path: Path, add_hii_region: bool = False, limits: dict[str, tuple[float, float]] | None = None
) -> napari.Viewer:
    """
    Sets up and returns a `Viewer` object from the .npz file. If the HII region is added, uses a gaussian
    filter to blur the HII region efrac boundary (0.01) into a visualisation resembling the stromgrenesque
    structure.
    """
    fields, voxel_kpc, star_label = load_cube(cube_path)

    # translate by half the boxsize in voxels along each axis so star is at centre (this works)
    offset = -voxel_kpc * (fields["h_dens"].shape[0] - 1) / 2
    # add units for napari's WCS
    placement = {"scale": (voxel_kpc,) * 3, "translate": (offset,) * 3, "units": ("kpc",) * 3}

    # if this is very laggy check the GPU env variables (llvmpipe means the cpu is taking over)
    viewer = napari.Viewer(ndisplay=3)
    for name, values in fields.items():
        viewer.add_image(
            values,
            name=NAMES[name],
            rendering="mip",
            colormap=CMAPS[name],
            contrast_limits=limits[name] if limits else None,
            **placement,
        )
    if add_hii_region:
        # filter arrays to hii region boundary, cast to float so they become 1.0 (in region) and 0.0 (outside), then
        # use the gaussian filter to blur the boundary so it takes the shape of the actual region
        # no particular reason for sigma = 1.0, it worked first time
        efrac_mask = gaussian_filter((fields["efrac"] > 0.01).astype(np.float32), sigma=1.0)
        viewer.add_image(
            efrac_mask,
            name="HII region",
            rendering="iso",
            iso_threshold=0.5,
            contrast_limits=(0, 0.5),
            colormap="blue",
            opacity=0.75,
            **placement,
        )

    # store this on the viewer
    title = viewer.canvas.overlays.text
    title.text = star_label

    return viewer


def add_scale_bar(ax: Axes, diagonal: float, scale_bar_kpc: float) -> None:
    """
    Manually puts a vertical scale bar on the left of a panel.
    """
    x = -1.04 * diagonal
    (bar,) = ax.plot([x, x], [-scale_bar_kpc / 2, scale_bar_kpc / 2], color="white", lw=2.5, clip_on=False)
    text = ax.text(
        1.03 * x, 0, f"{scale_bar_kpc:.0f} kpc", color="white", fontsize=14, rotation=90, ha="right", va="center"
    )

    # stop mpl from blowing these up
    ax.set_xlim(-diagonal, diagonal)
    for artist in (bar, text):
        artist.set_in_layout(False)


def build_figure(
    layers: list, star_label: str, boxsize_kpc: float, scale_bar_kpc: float = 5.0
) -> tuple[Figure, list[AxesImage]]:
    """
    Converts the napari view into an mpl figure. Returns the `Figure` object and a list of the
    layers in mpl form. Don't use the classic mplstyle for this one because it will add aesthetics
    for a static figure like tick markers onto the cubes.
    """
    # setup figure
    figsize = tuple(number / DPI for number in [2560, 960])  # pix to in
    fig, axes = plt.subplots(1, len(layers), figsize=figsize, facecolor="black", layout="constrained")
    # have to go into the lower API to narrow the figure for the scale bar
    fig.get_layout_engine().set(
        rect=(0.04, 0, 0.96, 1), w_pad=0.1, h_pad=0.1, wspace=0.05
    )  # but still leave some padding for the powerpoint
    fig.suptitle(star_label, color="white", fontsize=20)

    diagonal = boxsize_kpc / np.sqrt(2)  # for spinny
    images = []

    for ax, layer in zip(axes, layers, strict=True):
        ax: Axes
        # put in a figure with nothing in x/y but 3 rgb channels
        images.append(ax.imshow(np.zeros(shape=(1, 1, 3)), extent=(-diagonal, diagonal) * 2))
        ax.set_ylim(-boxsize_kpc / 2, boxsize_kpc / 2)
        ax.set_axis_off()
        ax.set_title(layer.name, color="white", fontsize=16, y=-0.07, va="top")  # move title below figure

        mappable = ScalarMappable(Normalize(*layer.contrast_limits), cmap=layer.colormap.name)
        cbar = fig.colorbar(mappable, cax=ax.inset_axes([1.04, 0, 0.03, 1]))

        # ticks only for the colourbar
        cbar.ax.tick_params(colors="white", which="both")
        cbar.outline.set_edgecolor("white")

    add_scale_bar(axes[0], diagonal=diagonal, scale_bar_kpc=scale_bar_kpc)

    return fig, images


def build_ages_figure(
    star_labels: list[str], limits: dict[str, tuple[float, float]], boxsize_kpc: float, scale_bar_kpc: float = 5.0
) -> tuple[Figure, np.ndarray]:
    """
    `build_figure` but for multiple ages on a single star.
    """
    n_ages, n_fields = len(star_labels), len(limits)
    fig, axes = plt.subplots(
        n_ages,
        n_fields,
        figsize=(2560 / DPI, 1440 / DPI),
        facecolor="black",
        layout="compressed",
        squeeze=False,
    )
    fig.get_layout_engine().set(w_pad=0.1, h_pad=0.06, wspace=0.03, hspace=0.0)

    diagonal = boxsize_kpc / np.sqrt(2)  # for spinny
    images = np.empty((n_ages, n_fields), dtype=object)

    for (row, col), ax in np.ndenumerate(axes):
        images[row, col] = ax.imshow(np.zeros(shape=(1, 1, 3)), extent=(-diagonal, diagonal) * 2)
        ax.set_ylim(-boxsize_kpc / 2, boxsize_kpc / 2)
        ax.set_axis_off()

    # label is "star (age, redshift)": the star is the title and the rest labels each row
    for ax, star_label in zip(axes[:, 0], star_labels, strict=True):
        star_name, _, age_and_redshift = star_label.rstrip(")").partition(" (")
        add_scale_bar(ax, diagonal=diagonal, scale_bar_kpc=scale_bar_kpc)
        ax.text(
            -1.35 * diagonal,
            0,
            age_and_redshift.replace(", ", "\n"),
            color="white",
            fontsize=16,
            ha="right",
            va="center",
        )
    fig.suptitle(star_name, color="white", fontsize=22)

    for col, (name, limit) in enumerate(limits.items()):
        axes[-1, col].set_title(NAMES[name], color="white", fontsize=16, y=-0.07, va="top")
        mappable = ScalarMappable(Normalize(*limit), cmap=CMAPS[name])
        cbar = fig.colorbar(mappable, ax=axes[:, col], fraction=0.05, pad=0.03, aspect=45)
        cbar.ax.tick_params(colors="white", which="both", labelsize=12)
        cbar.outline.set_edgecolor("white")

    return fig, images


def setup_camera(viewer: napari.Viewer, panel_px: int) -> None:
    """
    Snaps a burn-in screenshot to avoid an issue where the first frame is just a smudge; adjusts the
    zoom.
    """
    get_qapp().processEvents()
    viewer.screenshot()
    viewer.scene.camera.zoom = panel_px / (np.sqrt(2) * boxsize_kpc)


def take_frame(viewer: napari.Viewer, panel_px: int) -> np.ndarray:
    """
    Screenshots the whole panel so you have all datacubes side by side.
    """
    return viewer.screenshot(size=(panel_px, viewer.canvas.grid.shape[1] * panel_px))[:, :, :3]


def write_mp4(
    save_path: Path, frame_dir: Path, viewer: napari.Viewer, n_frames: int, framerate: int, frame_maker: Callable
) -> None:
    """
    Uses the `Viewer` object to create an mp4 of the datacube by taking screenshots, saving them to `frame_dir`, then
    stitching the frames into the mp4 with Britton's ffmpeg function.
    """

    console = instantiate_console()
    console.log("Creating mp4.")

    panel_px = 1000
    setup_camera(viewer, panel_px=panel_px)
    star_label = viewer.canvas.overlays.text.text
    layers = get_layers(viewer)

    with plt.rc_context(FONTS):
        fig, image_handles = build_figure(layers, star_label, boxsize_kpc)

        for idx in range(n_frames):
            frame_maker(idx)
            frame = take_frame(viewer, panel_px=panel_px)
            for handle, panel in zip(image_handles, np.hsplit(frame, len(layers)), strict=True):
                handle.set_data(panel)
            fig.savefig(frame_dir / f"frame_{idx:04d}.png", facecolor="black", dpi=DPI)

    plt.close(fig)

    assemble_film(frame_dir=frame_dir, output_path=save_path, framerate=framerate, width=2560)
    console.log(f"Successfully wrote mp4 to {save_path}.")

    # cleanup dir
    for frame in frame_dir.glob("*.png"):
        frame.unlink()
    console.log("Tidied frame directory.")

    # reset for interactive viewing
    viewer.canvas.grid.enabled = False
    viewer.reset_view()


def make_spinny(
    viewer: napari.Viewer,
    save_path: Path,
    frame_dir: Path,
    framerate: int,
    resolution_deg: float = 1.0,
) -> None:
    """
    Makes a .mp4 of separate-frame spinning boxes. They do spin in the same direction and I think when they
    don't this is genuinely an optical illusion.
    """
    # multipanel
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, len(get_layers(viewer)))

    n_frames = int(360.0 / resolution_deg)  # for reasons which should have been obvious to me, this needs to be an int
    angles = np.linspace(0.0, 360.0, n_frames, endpoint=False)

    # putting the helper function in here is easiest
    # the axis of rotation is z so x makes it spin and y makes it tumble
    def set_frame(idx: int) -> None:
        viewer.scene.camera.angles = (angles[idx], 0, 90)

    write_mp4(
        save_path=save_path,
        frame_dir=frame_dir,
        viewer=viewer,
        n_frames=n_frames,
        framerate=framerate,
        frame_maker=set_frame,
    )


def make_slicy(
    viewer: napari.Viewer,
    save_path: Path,
    frame_dir: Path,
    framerate: int,
    n_frames: int,
) -> None:
    """
    Makes an mp4 like the marathon acid trip sequence in 2001 space odyssey which sweeps through plane
    slices of the datacube.
    """
    layers = get_layers(viewer)
    n_cells = layers[0].data.shape[0]
    voxel_kpc = layers[0].scale[0]

    # geometry
    half_width = n_cells * voxel_kpc / 2
    centre = (n_cells - 1) / 2
    depths = np.linspace(-half_width + 0.5, half_width - 0.5, n_frames) / voxel_kpc + centre

    # set up IMAX camera crew
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, len(get_layers(viewer)))
    viewer.scene.camera.angles = (0, 0, 90)
    viewer.scene.camera.center = (0, 0, 0)

    for layer in layers:
        layer.depiction = "plane"
        layer.plane.normal = (0, 1, 0)
        layer.plane.thickness = 1

    def set_frame(idx: int) -> None:
        for layer in layers:
            layer.plane.position = (centre, depths[idx], centre)

    write_mp4(
        save_path=save_path,
        frame_dir=frame_dir,
        viewer=viewer,
        n_frames=n_frames,
        framerate=framerate,
        frame_maker=set_frame,
    )

    # reset for interactive
    for layer in layers:
        layer.depiction = "volume"


def make_multiple_spinnies(
    cube_paths: list[Path],
    save_path: Path,
    frame_dir: Path,
    framerate: int,
    resolution_deg: float = 1.0,
    add_hii_region: bool = False,
) -> None:
    """
    Makes the spinny mp4, but for multiple ages (for a single star), which requires doing basically everything over
    again: renders each age separately, saves frames, does the stacking in post with mpl.
    """
    console = instantiate_console()
    limits = get_limits(cube_paths)
    panel_px = 800  # make slightly smaller

    n_frames = int(360.0 / resolution_deg)
    angles = np.linspace(0.0, 360.0, n_frames, endpoint=False)
    star_labels: list[str] = []

    with plt.rc_context(FONTS):
        for row, cube_path in enumerate(cube_paths):
            console.log(f"Rendering {cube_path.name}.")
            viewer = setup_viewer(cube_path, add_hii_region=add_hii_region, limits=limits)
            star_labels.append(viewer.canvas.overlays.text.text)
            viewer.canvas.grid.enabled = True
            viewer.canvas.grid.shape = (1, len(limits))
            setup_camera(viewer, panel_px=panel_px)

            for idx, angle in enumerate(angles):
                viewer.scene.camera.angles = (angle, 0, 90)
                plt.imsave(frame_dir / f"age{row}_{idx:04d}.png", take_frame(viewer, panel_px=panel_px))
            viewer.close()  # otherwise every cube stays in memory

        console.log("Stacking the cubes!")
        fig, images = build_ages_figure(star_labels, limits, boxsize_kpc)
        for idx in range(n_frames):
            for row, row_images in enumerate(images):
                frame = plt.imread(frame_dir / f"age{row}_{idx:04d}.png")[:, :, :3]
                for image, panel in zip(row_images, np.hsplit(frame, len(limits)), strict=True):
                    image.set_data(panel)
            fig.savefig(frame_dir / f"frame_{idx:04d}.png", facecolor="black", dpi=DPI)
        plt.close(fig)

        assemble_film(frame_dir=frame_dir, output_path=save_path, framerate=framerate, width=2560)

    console.log(f"Successfully wrote mp4 to {save_path}!")

    for frame_path in frame_dir.glob("*.png"):
        frame_path.unlink()


def find_star_cubes(cube_dir: Path) -> dict[str, list[Path]]:
    """
    Globs over `cube_dir`, returns a dict keyed by star name containing a list of its cube paths.
    """
    stars = sorted({path.name.split("_")[0] for path in cube_dir.glob("*_*Myr_napari.npz")})
    return {
        star: sorted(
            cube_dir.glob(f"{star}_*Myr_napari.npz"),
            key=lambda path: float(path.name.split("_")[1].removesuffix("Myr")),
        )
        for star in stars
    }


def stack_mp4s(spinny_path: Path, slicy_path: Path, output_path: Path) -> None:
    """
    Stacks the spinny (top) and slicy (bottom).
    """
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-stream_loop",  # slicy is twice the length of spinny so loop spinny twice
            str(1),
            "-i",
            str(spinny_path),
            "-i",
            str(slicy_path),
            "-filter_complex",
            "[0:v][1:v]vstack=inputs=2:shortest=1,format=yuv420p",
            "-vcodec",
            "libx264",
            "-crf",
            "16",
            str(output_path),
        ],
        check=True,
    )


if __name__ == "__main__":
    import napari
    from napari.qt import get_qapp

    config = load_config()
    console = instantiate_console()
    boxsize_kpc = config.plots.boxsize_kpc
    framerate = int(1.0e3 / config.plots.frame_delay_ms)

    frame_dir = config.plots.napari_frame_dir
    frame_dir.mkdir(parents=True, exist_ok=True)

    # quick parser
    parser = argparse.ArgumentParser(prog="napari launcher")
    parser.add_argument("cube_path", type=Path, nargs="?", help="not needed if do_all_ages is on")
    cube_path: Path | None = parser.parse_args().cube_path

    if config.plots.do_all_ages:
        star_cubes = find_star_cubes(Path.cwd())
        if not star_cubes:
            raise FileNotFoundError("no cubes found!")

        for star, cube_paths in star_cubes.items():
            console.log(f"{star}: found {len(cube_paths)} cubes.")
            make_multiple_spinnies(
                cube_paths=cube_paths,
                save_path=frame_dir / f"{star}_all_ages.mp4",
                frame_dir=frame_dir,
                framerate=framerate,
                resolution_deg=config.plots.angular_resolution_deg,
                add_hii_region=config.plots.add_hii_region,
            )

    else:
        viewer = setup_viewer(cube_path, add_hii_region=config.plots.add_hii_region)

        if config.plots.save_box_gif:
            n_frames = int(360.0 / config.plots.angular_resolution_deg)

            spinny_path = config.plots.napari_frame_dir / f"{cube_path.stem}_spinny.mp4"
            make_spinny(
                viewer=viewer,
                save_path=spinny_path,
                frame_dir=frame_dir,
                framerate=framerate,
                resolution_deg=config.plots.angular_resolution_deg,
            )

            slicy_path = config.plots.napari_frame_dir / f"{cube_path.stem}_slicy.mp4"
            make_slicy(
                viewer=viewer,
                save_path=slicy_path,
                frame_dir=frame_dir,
                framerate=framerate,
                n_frames=n_frames * 2,
            )

            stack_mp4s(
                spinny_path=spinny_path,
                slicy_path=slicy_path,
                output_path=config.plots.napari_frame_dir / f"{cube_path.stem}_stacked.mp4",
            )

        if config.plots.interactive_view:
            napari.run()
