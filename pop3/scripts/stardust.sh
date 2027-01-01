#!/bin/bash
#SBATCH --job-name=cloudy        # Job name
#SBATCH --partition=all    # Partition or queue name
#SBATCH --nodes=4                     # Number of nodes
#SBATCH --ntasks-per-node=24           # Number of tasks per node
#SBATCH --cpus-per-task=1             # Number of CPU cores per task
#SBATCH --time=1-00:00:00                # Maximum runtime (D-HH:MM:SS)
#SBATCH --mail-type=END               # Send email at job completion
#SBATCH --mail-user=jp@duminy.org    # Email address for notifications
#SBATCH --output=/dev/null
#SBATCH --error=cloudy-%j.err

eval "$(conda shell.bash hook)"
conda activate mphys
cd "${SLURM_SUBMIT_DIR}"
mpiexec python -m mpi4py.futures -m pop3.cloudy.stardust -f
