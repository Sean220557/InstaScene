#!/bin/bash

# Set LD_LIBRARY_PATH for torch libraries
export LD_LIBRARY_PATH=/home/meta2/miniconda3/envs/instascene/lib/python3.9/site-packages/torch/lib:${LD_LIBRARY_PATH:-}

# Run the original segmentation script
bash run_segmentation.sh "$@"

