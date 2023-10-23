#!/bin/bash

# Loop from 1 to 256
for t in {1..256}; do
  # Run srun with the current value of t
  srun --quiet --nodes=1 --exclusive --partition=class1 ./main -n 1 -t $t 4096 4096 4096
done

