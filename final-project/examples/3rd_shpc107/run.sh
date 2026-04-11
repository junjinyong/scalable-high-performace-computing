#!/bin/bash

# # of nodes: 4
# # of input: 8192
# Maximum performance: 21144.179322 inputs/sec

: ${NODES:=4}
: ${TMPDIR:=/home/s2/shpc107/tmp}

rm data
ln -s /home/s2/data data

salloc -N 4 --exclusive --partition=class1  --gres=gpu:4          \
  mpirun --bind-to none -mca btl ^openib -npernode 1              \
  numactl --physcpubind 0-63                                      \
  ./classifier -n 8192 -v

# salloc -N $NODES --exclusive --partition=class1  --gres=gpu:4     \
#   mpirun --bind-to none -mca btl ^openib -npernode 1              \
#   numactl --physcpubind 0-63                                      \
#   ./classifier $@

# salloc -N $NODES --exclusive --partition=class1  --gres=gpu:4     \
#   mpirun --bind-to none -mca btl ^openib -npernode 1              \
#   numactl --physcpubind 0-63                                      \
#   nsys profile --cudabacktrace=all                                \
#   ./classifier $@

# salloc -N $NODES --exclusive --partition=class1  --gres=gpu:4     \
#   mpirun --bind-to none -mca btl ^openib -npernode 1              \
#   numactl --physcpubind 0-63                                      \
#   ncu -o ncu_report_1 -f --set full                               \
#   ./classifier $@
