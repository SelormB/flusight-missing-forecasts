#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=flu_profile
#SBATCH --output=/projects/%u/flusight/logs/profile_%j.out

module purge
module load miniforge
conda activate /projects/$USER/flusight/envs/flu

python /projects/$USER/flusight/code/01_missingness_profile.py \
  --hub /scratch/alpine/$USER/flusight/data/FluSight-forecast-hub \
  --out /projects/$USER/flusight/results/01_profile
