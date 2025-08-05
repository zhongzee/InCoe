#!/bin/bash

conda activate GeCoin

METADATA_ROOT="./nexus/coco/vitB32/GeCoin_llm_detail_GeCoin"

python train_net_detic_coco.py \
        --num-gpus 8 \
        --config-file ./configs_detic/coco/Detic_OVCOCO_CLIP_R50_1x_max-size_caption.yaml \
        --eval-only \
        MODEL.WEIGHTS ./models/detic/coco_ovod/Detic_OVCOCO_CLIP_R50_1x_max-size_caption.pth \
        MODEL.RESET_CLS_TESTS True \
        MODEL.TEST_CLASSIFIERS "('${METADATA_ROOT}/coco_clip_hrchy_l1.npy',)" \
        MODEL.TEST_NUM_CLASSES "(80,)" \
        MODEL.MASK_ON False