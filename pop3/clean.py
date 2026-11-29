"""

Small helper to clean run dirs from the command line.

"""

import argparse
from pathlib import Path

import healpy as hp

from .cloudy import clean_model_dirs

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean all Cloudy model dirs in current directory.")
    parser.add_argument("n_side", help="n_side argument (n_rays = 12 * n_side **2)", type=int)

    clean_model_dirs(output_dir=Path("./"), n_rays=hp.nside2npix(parser.parse_args().n_side))
