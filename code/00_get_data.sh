#!/bin/bash
# Download the three CDC forecast hubs (public GitHub repositories) to scratch.
# Run once on a login node:   bash code/00_get_data.sh
# The analysis used the hubs as of late November 2026; results for later dates will differ as
# new rounds are added and target data are revised.
set -e
D=/scratch/alpine/$USER/flusight/data; mkdir -p $D /scratch/alpine/$USER/flusight/cache; cd $D
[ -d FluSight-forecast-hub ] || git clone -q --depth 1 https://github.com/cdcepi/FluSight-forecast-hub.git
[ -d covid19-forecast-hub ]  || git clone -q --depth 1 https://github.com/CDCgov/covid19-forecast-hub.git
[ -d rsv-forecast-hub ]      || git clone -q --depth 1 https://github.com/CDCgov/rsv-forecast-hub.git
for h in FluSight-forecast-hub covid19-forecast-hub rsv-forecast-hub; do
  echo "$h $(git -C $h log -1 --format='%H %cs')"
done
