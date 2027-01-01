"""

(not for cuillin) quick napari loader.

This runs on my laptop so the visualisation packages are not module level.

"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from ..utils import instantiate_console, load_config
from .create_star_film import assemble_film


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
    placement = {"scale": (voxel_kpc,) * 3, "translate": (offset,) * 3}

    # set font before making viewer for the label (changes GUI too funnily)
    app = get_qapp()
    font = app.font()
    font.setFamily("AVHershey Duplex")
    app.setFont(font)

    # if this is very laggy check the GPU env variables (llvmpipe means the cpu is taking over)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(log_h_dens, name="log n(H) [cm**-3]", rendering="mip", colormap="magma", **placement)
    viewer.add_image(
        efrac,
        name="Electron Fraction",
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

    label = viewer.canvas.overlays.text
    label.text = star_label
    label.position = "top_center"
    label.font_size = 20
    label.color = "white"
    label.visible = True

    return viewer


def write_mp4(
    save_path: Path,
    frame_dir: Path,
    viewer: napari.Viewer,
    resolution_deg: float = 1.0,
    frame_delay_ms: float = 0.25,
    add_hii_region: bool = False,
) -> None:
    """
    Uses the `Viewer` object to create a gif of the datacube by taking screenshots at the angular resolution specified
    by `resolution_deg`, then stitching them together with delay `frame_delay_ms`.
    """
    import imageio.v3 as iio

    viewer.canvas.grid.enabled = True
    shape = (1, 3) if add_hii_region else (1, 2)
    viewer.canvas.grid.shape = shape

    console = instantiate_console()
    console.log("Creating mp4.")

    n_frames = int(360.0 / resolution_deg)  # for reasons which should have been obvious to me, this needs to be an int
    framerate = int(1.0e3 / frame_delay_ms)
    viewer.scene.camera.zoom *= 0.5  # zoom out from default
    angles = np.linspace(0.0, 360.0, n_frames, endpoint=False)

    # burn in screenshot
    get_qapp().processEvents()
    viewer.screenshot()

    for idx, angle in enumerate(angles):
        # the axis of rotation is z so x makes it spin and y makes it tumble
        viewer.scene.camera.angles = (angle, 0, 90)
        screenshot = viewer.screenshot()
        frame = screenshot[:, :, :3]  # only store rgb layers no opacity
        iio.imwrite(frame_dir / f"frame_{idx:04d}.png", frame)

    assemble_film(frame_dir=frame_dir, output_path=save_path, framerate=framerate)
    console.log(f"Successfully wrote mp4 to {save_path}.")

    # cleanup dir
    for frame in frame_dir.glob("*.png"):
        frame.unlink()
    console.log("Tidied frame directory.")

    # reset for interactive viewing
    viewer.canvas.grid.enabled = False
    viewer.reset_view()


if __name__ == "__main__":
    import napari
    from napari.qt import get_qapp

    config = load_config()
    console = instantiate_console()
    boxsize_kpc = config.plots.boxsize_kpc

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
        write_mp4(
            save_path=save_path,
            frame_dir=frame_dir,
            viewer=viewer,
            resolution_deg=config.plots.angular_resolution_deg,
            frame_delay_ms=config.plots.frame_delay_ms,
            add_hii_region=config.plots.add_hii_region,
        )

    if config.plots.interactive_view:
        napari.run()
