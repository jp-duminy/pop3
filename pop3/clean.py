"""

Small helper to clean run dirs from the command line.

"""

import argparse
from pathlib import Path

import healpy as hp

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean all Cloudy model dirs in current directory.")
    parser.add_argument("n_side", help="n_side argument (n_rays = 12 * n_side **2)", type=int)

    output_dir = Path("./")
    n_rays = hp.nside2npix(parser.parse_args().n_side)

    print(f"Clearing up model working directories in {output_dir}")

    successes = 0
    for run_id in range(n_rays):
        model_dir = output_dir / str(run_id)
        if not model_dir.is_dir():
            print(f"{model_dir} does not exist.")
            continue

        for run_file in model_dir.iterdir():
            run_file.unlink()  # severs symlinks but the original files live on

        model_dir.rmdir()
        successes += 1

    print(f"Successfully cleaned up {successes:,} directories!")
