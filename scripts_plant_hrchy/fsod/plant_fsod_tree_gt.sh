#!/bin/bash

conda activate GeCoin

cd GeCoin_cls || exit

echo "Planting FSOD ground-truth hierarchy tree to: GeCoin/fsod_annotations/fsod_hierarchy_tree.json"

python -W ignore plant_fsod_hrchy_tree.py