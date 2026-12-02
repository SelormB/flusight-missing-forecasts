#!/bin/bash
# Step 4: real-time interval rescaling for the flu, COVID-19 and RSV hubs.
#   sbatch 04_realtime_multihub.sh        rescaling, factors 0.40-3.00 (narrowing allowed) -> results/04_realtime_multihub
#   sbatch 04_realtime_multihub.sh 1.0    widening only, factors 1.00-3.00 -> results/04_realtime_multihub_widen_only
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=flu_step4
#SBATCH --output=/projects/%u/flusight/logs/step4_%j.out

module purge
module load miniforge
conda activate /projects/$USER/flusight/envs/flu
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

D=/scratch/alpine/$USER/flusight/data
cd $D
# COVID-19 and RSV hubs (downloaded once; about 1 GB and 0.4 GB)
[ -d covid19-forecast-hub ] || git clone -q --depth 1 https://github.com/CDCgov/covid19-forecast-hub.git
[ -d rsv-forecast-hub ]     || git clone -q --depth 1 https://github.com/CDCgov/rsv-forecast-hub.git

SMIN=${1:-0.40}
cd /projects/$USER/flusight/code
OUT=/projects/$USER/flusight/results/04_realtime_multihub
C=/scratch/alpine/$USER/flusight/cache
python 04_realtime_multihub.py --disease flu   --hub $D/FluSight-forecast-hub --cache $C/flusight_quantiles.parquet --out $OUT --smin $SMIN
python 04_realtime_multihub.py --disease covid --hub $D/covid19-forecast-hub  --cache $C/covid_quantiles.parquet   --out $OUT --smin $SMIN
python 04_realtime_multihub.py --disease rsv   --hub $D/rsv-forecast-hub      --cache $C/rsv_quantiles.parquet     --out $OUT --smin $SMIN
