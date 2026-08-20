#!/bin/bash

PYTHON_SCRIPT="convert_dataset.py"
DASO_DATASET_NAME="${DASO_DATASET_NAME:-Industrial_and_Scientific}"
DASO_INPUT_DIR="${DASO_INPUT_DIR:-data/Amazon18/${DASO_DATASET_NAME}}"
DASO_OUTPUT_DIR="${DASO_OUTPUT_DIR:-data/Amazon18}"

echo "Start converting ${DASO_DATASET_NAME} ..."

python "${PYTHON_SCRIPT}" \
    --dataset_name "${DASO_DATASET_NAME}" \
    --data_dir "${DASO_INPUT_DIR}" \
    --output_dir "${DASO_OUTPUT_DIR}" \
    --category "${DASO_DATASET_NAME}" \
    --seed 42

echo "Finished!"
