#!/bin/bash
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=flu_gpu
#SBATCH --output=/projects/%u/flusight/logs/gpu_%j.out

module purge
module load miniforge
conda activate /projects/$USER/flusight/envs/flu

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

python /projects/$USER/flusight/code/02_score_gpu.py \
  --hub /scratch/alpine/$USER/flusight/data/FluSight-forecast-hub \
  --out /projects/$USER/flusight/results/02_scores \
  --workers 8 --boot 10000 --seed 100
