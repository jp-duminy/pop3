"""

(not for cuillin) quick napari loader.

This runs on my laptop so the visualisation packages are not module level.

"""

import argparse
from pathlib import Path

import numpy as np

from ..utils import instantiate_console, load_config


def setup_viewer(cube_path: Path) -> napari.Viewer:
    """
    Sets up and returns a `Viewer` object from the .npz file.
    """
    with np.load(cube_path) as cube:
        log_h_dens: np.ndarray = np.log10(cube["h_dens"])
        efrac: np.ndarray = cube["efrac"]
        voxel_kpc = float(cube["voxel_kpc"]) if "voxel_kpc" in cube else config.plots.boxsize_kpc / log_h_dens.shape[0]

    # translate by half the boxsize in voxels along each axis so star is at centre (this works)
    offset = -voxel_kpc * (log_h_dens.shape[0] - 1) / 2
    placement = {"scale": (voxel_kpc,) * 3, "translate": (offset,) * 3}

    # if this is very laggy check the GPU env variables (llvmpipe means the cpu is taking over)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(log_h_dens, name="log n(H) [cm**-3]", rendering="mip", colormap="magma", **placement)
    viewer.add_image(
        efrac,
        name="efrac (HII region)",
        rendering="iso",
        iso_threshold=10**-2,
        opacity=0.85,  # initialise at this for the gif, can tune it down in the GUI
        colormap="cyan",
        **placement,
    )

    return viewer


def write_gif(
    save_path: Path, viewer: napari.Viewer, resolution_deg: float = 1.0, frame_delay_ms: float = 0.25
) -> None:
    """
    Uses the `Viewer` object to create a gif of the datacube by taking screenshots at the angular resolution specified
    by `resolution_deg`, then stitching them together with delay `frame_delay_ms`.
    """
    import imageio.v3 as iio

    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, 2)

    console = instantiate_console()
    console.log("Creating gif.")

    n_frames = int(360.0 / resolution_deg)  # for reasons which should have been obvious to me, this needs to be an int
    viewer.scene.camera.zoom *= 0.5  # zoom out from default
    angles = np.linspace(0.0, 360.0, n_frames)
    frames = []

    for angle in angles:
        # the axis of rotation is z so x makes it spin and y makes it tumble
        viewer.scene.camera.angles = (angle, 0, 90)
        screenshot = viewer.screenshot()
        frames.append(screenshot[:, :, :3])  # only store rgb layers no opacity

    sequence = np.stack(frames)
    iio.imwrite(save_path, sequence, duration=frame_delay_ms, loop=0)
    console.log(f"Successfully wrote gif to {save_path}.")

    # reset for interactive viewing
    viewer.canvas.grid.enabled = False
    viewer.reset_view()


if __name__ == "__main__":
    import napari

    config = load_config()
    console = instantiate_console()
    boxsize_kpc = config.plots.boxsize_kpc

    # quick parser
    parser = argparse.ArgumentParser(prog="napari launcher")
    parser.add_argument("cube_path", type=Path)

    viewer = setup_viewer(parser.parse_args().cube_path)

    if config.plots.save_box_gif:
        write_gif(
            save_path=Path("spinning_box.gif"),
            viewer=viewer,
            resolution_deg=config.plots.angular_resolution_deg,
            frame_delay_ms=config.plots.frame_delay_ms,
        )

    if config.plots.interactive_view:
        napari.run()
