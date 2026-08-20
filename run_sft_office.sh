#!/bin/bash

export NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/sft_office_qwen2.5-1.5b-instruct}"

for category in "Office_Products"; do
    train_file=$(ls -f ./data/Amazon/train/${category}*11.csv)
    eval_file=$(ls -f ./data/Amazon/valid/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon/info/${category}*.txt)

    torchrun --nproc_per_node 4 \
        --master_addr "${MASTER_ADDR}" \
        --master_port "${MASTER_PORT}" \
        sft.py \
        --base_model "${BASE_MODEL}" \
        --batch_size 1024 \
        --micro_batch_size 16 \
        --train_file "${train_file}" \
        --eval_file "${eval_file}" \
        --output_dir "${OUTPUT_DIR}" \
        --wandb_project daso \
        --wandb_run_name sft_office \
        --category "${category}" \
        --train_from_scratch False \
        --seed 42 \
        --sid_index_path ./data/Amazon/index/Office_Products.index.json \
        --item_meta_path ./data/Amazon/index/Office_Products.item.json \
        --freeze_LLM False
done
