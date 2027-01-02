"""

(not for cuillin) quick napari loader.

This runs on my laptop so the visualisation packages are not module level.

"""

import argparse
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..utils import instantiate_console, load_config
from .create_star_film import assemble_film

NAMES: dict[str, str] = {
    "efrac": "n(e⁻) / n(H)",
    "h_dens": "log₁₀ n(H) [cm⁻³]",  # r strs don't work so have to use unicode labels
}


def setup_viewer(cube_path: Path, add_hii_region: bool = False, add_labels: bool = True) -> napari.Viewer:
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

    # set font before making viewer for the label (changes GUI too funnily)
    app = get_qapp()
    font = app.font()
    font.setFamily("AVHershey Duplex")
    app.setFont(font)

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

    if add_labels:
        add_annotations(
            viewer=viewer,
            star_label=star_label,
            scale_bar_length=5.0,
            major_fontsize=30,
            minor_fontsize=22,
        )

    return viewer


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

    viewer.scene.camera.zoom *= 0.5  # zoom out from default

    for idx in range(n_frames):
        frame_maker(idx)
        screenshot = viewer.screenshot(size=(1280, 2560))
        frame = screenshot[:, :, :3]  # only store rgb layers no opacity
        iio.imwrite(frame_dir / f"frame_{idx:04d}.png", frame)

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

    viewer.canvas.overlays.scale_bar.visible = True  # goes on top so turn this off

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
    viewer.canvas.overlays.text.visible = False  # goes on bottom so turn this off
    viewer.canvas.overlays.scale_bar.visible = False  # vice versa for the scale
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


def add_annotations(
    viewer: napari.Viewer,
    star_label: str,
    scale_bar_length: float = 5.0,
    major_fontsize: int = 32,
    minor_fontsize: int = 24,
) -> None:
    """
    Adds all the necessary annotations to a `Viewer` object.

    # NOTE: the default font sizes come out quite small with the large canvas (2560) I'm working on so this ups
    them into the high 20s/low 30s (guessing).
    """
    # add title bar
    title = viewer.canvas.overlays.text
    title.text = star_label
    title.position = "top_center"
    title.font_size = major_fontsize
    title.color = "white"
    title.visible = True

    # scale bar: napari can't do a vertical bar so goes on the bottom of each panel
    # trying to do mplesque axes is a pain
    scale_bar = viewer.canvas.overlays.scale_bar
    scale_bar.gridded = True  # apply to each panel
    scale_bar.length = scale_bar_length
    scale_bar.font_size = minor_fontsize
    scale_bar.position = "bottom_center"
    scale_bar.visible = False

    # colourbars
    for name in NAMES.values():  # NOTE: loop like this otherwise when adding the HII region overlay it bugs out
        layer = viewer.layers[name]
        cbar = layer.colorbar
        cbar.position = "middle_right"
        cbar.size = (30, 600)  # x, y
        cbar.font_size = minor_fontsize
        cbar.visible = True

    # subtitles
    for name in NAMES.values():
        layer = viewer.layers[name]
        subtitle = layer.name_overlay
        subtitle.position = "bottom_center"
        subtitle.font_size = minor_fontsize
        subtitle.color = "white"
        subtitle.visible = True


if __name__ == "__main__":
    import imageio.v3 as iio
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
