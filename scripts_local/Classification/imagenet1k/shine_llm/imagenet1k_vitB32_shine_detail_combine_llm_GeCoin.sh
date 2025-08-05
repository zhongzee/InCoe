#!/bin/bash

activateAndRun() {
    # Activate the conda environment
    conda activate GeCoin

    # Change to the specified directory, exit if it fails
    cd GeCoin_cls || exit

   # If you wanna test inference speed, change --num_runs to 10
    python -W ignore zeroshot_GeCoin.py \
              --model_size "ViT-B/32" \
              --method "GeCoin" \
              --hierarchy_tree_path "./GeCoin_cls/hrchy_imagenet1k/imagenet1k_detail_llm_composed.json" \
              --batch_size 1 \
              --num_runs 10
}

# Call the function
activateAndRun

