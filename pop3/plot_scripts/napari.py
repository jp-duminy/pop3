"""

(not for cuillin) quick napari loader.

This runs on my laptop so the visualisation packages are not module level.

"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.image import AxesImage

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

# mpl hassle
NAMES: dict[str, str] = {
    "efrac": r"$n_{\rm e^{-}} / n_{\rm H}$",
    "h_dens": r"$\log_{10}\, n_{\rm H}$ [cm$^{-3}$]",
}
MPLSTYLE = Path.home() / "classic.mplstyle"
FONT_DIR = Path("/home/jpduminy/.local/share/fonts/hershey/")
for path in FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(path)
style = matplotlib.rc_params_from_file(MPLSTYLE, use_default_template=False)
FONTS = {key: value for key, value in style.items() if key.startswith(("font.", "mathtext.")) or "weight" in key}


def setup_viewer(cube_path: Path, add_hii_region: bool = False) -> napari.Viewer:
    """
    Sets up and returns a `Viewer` object from the .npz file. If the HII region is added, uses a gaussian
    filter to blur the HII region efrac boundary (0.01) into a visualisation resembling the stromgrenesque
    structure.
    """
    with np.load(cube_path) as cube:
        log_h_dens: np.ndarray = np.log10(cube["h_dens"])
        efrac: np.ndarray = cube["efrac"]
        voxel_kpc = float(cube["voxel_kpc"]) if "voxel_kpc" in cube else config.plots.boxsize_kpc / log_h_dens.shape[0]
        star_label: str = cube["label"].item()

    # translate by half the boxsize in voxels along each axis so star is at centre (this works)
    offset = -voxel_kpc * (log_h_dens.shape[0] - 1) / 2
    # add units for napari's WCS
    placement = {"scale": (voxel_kpc,) * 3, "translate": (offset,) * 3, "units": ("kpc",) * 3}

    # if this is very laggy check the GPU env variables (llvmpipe means the cpu is taking over)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(log_h_dens, name=NAMES["h_dens"], rendering="mip", colormap="magma", **placement)
    viewer.add_image(
        efrac,
        name=NAMES["efrac"],
        rendering="mip",
        colormap="turbo",
        **placement,
    )
    if add_hii_region:
        # filter arrays to hii region boundary, cast to float so they become 1.0 (in region) and 0.0 (outside), then
        # use the gaussian filter to blur the boundary so it takes the shape of the actual region
        # no particular reason for sigma = 1.0, it worked first time
        efrac_mask = gaussian_filter((efrac > 0.01).astype(np.float32), sigma=1.0)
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


def build_figure(
    layers: list, star_label: str, boxsize_kpc: float, scale_bar_kpc: float = 5.0
) -> tuple[Figure, list[AxesImage]]:
    """
    Converts the napari view into an mpl figure. Returns the `Figure` object and a list of the
    layers in mpl form. Don't use the classic mplstyle for this one because it will add aesthetics
    for a static figure like tick markers onto the cubes.
    """
    # setup figure
    figsize = tuple(number / 200 for number in [2560, 960])  # pix to in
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

    # manually put the scale bar on
    x = -1.04 * diagonal
    (bar,) = axes[0].plot([x, x], [-scale_bar_kpc / 2, scale_bar_kpc / 2], color="white", lw=2.5, clip_on=False)
    text = axes[0].text(
        1.03 * x, 0, f"{scale_bar_kpc:.0f} kpc", color="white", fontsize=14, rotation=90, ha="right", va="center"
    )

    # stop mpl from blowing these up
    axes[0].set_xlim(-diagonal, diagonal)
    for artist in (bar, text):
        artist.set_in_layout(False)

    return fig, images


def write_mp4(
    save_path: Path, frame_dir: Path, viewer: napari.Viewer, n_frames: int, framerate: int, frame_maker: Callable
) -> None:
    """
    Uses the `Viewer` object to create an mp4 of the datacube by taking screenshots, saving them to `frame_dir`, then
    stitching the frames into the mp4 with Britton's ffmpeg function.
    """

    console = instantiate_console()
    console.log("Creating mp4.")

    # burn in screenshot
    get_qapp().processEvents()
    viewer.screenshot()
    star_label = viewer.canvas.overlays.text.text

    n_panels = viewer.canvas.grid.shape[1]
    panel_px = 1000
    viewer.scene.camera.zoom = panel_px / (np.sqrt(2) * boxsize_kpc)
    layers = [viewer.layers[NAMES["h_dens"]], viewer.layers[NAMES["efrac"]]]

    # HACK: get the hershey fonts
    style = matplotlib.rc_params_from_file(MPLSTYLE, use_default_template=False)
    fonts = {key: value for key, value in style.items() if key.startswith(("font.", "mathtext.")) or "weight" in key}

    with plt.rc_context(fonts):
        fig, image_handles = build_figure(layers, star_label, boxsize_kpc)

        for idx in range(n_frames):
            frame_maker(idx)
            frame = viewer.screenshot(size=(panel_px, n_panels * panel_px))[:, :, :3]
            for handle, panel in zip(image_handles, np.hsplit(frame, n_panels), strict=True):
                handle.set_data(panel)
            fig.savefig(frame_dir / f"frame_{idx:04d}.png", facecolor="black", dpi=200)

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
    viewer.canvas.grid.shape = (1, 2)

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
    layers = [viewer.layers[NAMES["h_dens"]], viewer.layers[NAMES["efrac"]]]
    n_cells = layers[0].data.shape[0]
    voxel_kpc = layers[0].scale[0]

    # geometry
    half_width = n_cells * voxel_kpc / 2
    centre = (n_cells - 1) / 2
    depths = np.linspace(-half_width + 0.5, half_width - 0.5, n_frames) / voxel_kpc + centre

    # set up IMAX camera crew
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, 2)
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


# TODO: think about stacking spinny cubes from different ages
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

    # quick parser
    parser = argparse.ArgumentParser(prog="napari launcher")
    parser.add_argument("cube_path", type=Path)
    cube_path: Path = parser.parse_args().cube_path

    viewer = setup_viewer(cube_path, add_hii_region=config.plots.add_hii_region)

    frame_dir = config.plots.napari_frame_dir
    if not frame_dir.exists():
        frame_dir.mkdir()
    save_path = cube_path.with_suffix(".mp4")

    if config.plots.save_box_gif:
        framerate = int(1.0e3 / config.plots.frame_delay_ms)
        n_frames = int(360.0 / config.plots.angular_resolution_deg)

        spinny_path = config.plots.napari_frame_dir / f"{cube_path.stem}_spinny.mp4"
        make_spinny(
            viewer=viewer,
            save_path=spinny_path,
            frame_dir=frame_dir,
            framerate=framerate,
            resolution_deg=config.plots.angular_resolution_deg,
        )
        start = -(boxsize_kpc / 2) + 0.5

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
