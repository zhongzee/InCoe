#!/bin/bash

conda activate GeCoin

cd GeCoin_cls || exit

echo "Planting ImageNet-1k WordNet hierarchy ground-truth hierarchy tree to: GeCoin_cls/imagenet1k"

python -W ignore plant_hierarchy.py --source "wordnet"