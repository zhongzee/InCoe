#!/bin/bash

conda activate GeCoin

cd GeCoin_cls || exit

echo "Planting iNat ground-truth hierarchy tree to: GeCoin/inat_annotations/inat_hierarchy_tree.json"

python -W ignore plant_inat_hrchy_tree.py