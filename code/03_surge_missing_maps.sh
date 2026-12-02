#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=flu_step3
#SBATCH --output=/projects/%u/flusight/logs/step3_%j.out

module purge
module load miniforge
conda activate /projects/$USER/flusight/envs/flu
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH     # fixes the GLIBCXX warning

cd /projects/$USER/flusight/code
python 03_surge_missing_maps.py \
  --hub   /scratch/alpine/$USER/flusight/data/FluSight-forecast-hub \
  --cache /scratch/alpine/$USER/flusight/cache/flusight_quantiles.parquet \
  --states /projects/$USER/flusight/code/us-states.json \
  --out   /projects/$USER/flusight/results/03_surge_missing_maps \
  --workers 8 --boot 10000 --seed 100
