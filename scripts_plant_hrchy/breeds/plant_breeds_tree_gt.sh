#!/bin/bash

conda activate GeCoin

cd GeCoin_cls || exit

echo "Planting BREEDS hierarchy ground-truth hierarchy tree to: GeCoin_cls/hrchy_breeds"

python -W ignore plant_hierarchy.py --source "breeds"