#!/usr/bin/env bash
# Reference LoRA training with precomputed decision labels and the patched ms-swift.
set -euo pipefail

export RESTOREJEV_DATA_DIR="${RESTOREJEV_DATA_DIR:-./data/restorejev}"
export DECISION_CHOICE_SLOTS="${DECISION_CHOICE_SLOTS:-26}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.5-9B}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/restorejev_qwen35_9b_lora}"
NPROC="${NPROC:-8}"

for split in train val; do
  test -s "${RESTOREJEV_DATA_DIR}/$split.jsonl" || { echo "Missing $split.jsonl"; exit 1; }
done
python -c 'from swift.template.templates.decision import GenericDecisionVLTemplate; from swift.dataset.preprocessor.decision import GenericDecisionPreprocessor'
mkdir -p "${OUTPUT_DIR}"

NPROC_PER_NODE="${NPROC}" swift sft \
  --model "${BASE_MODEL}" \
  --model_type generic_decision_vl \
  --template generic_decision_vl \
  --task_type decision \
  --loss_type scoring \
  --lazy_tokenize true \
  --external_plugins restorejev/dataset_plugin.py \
  --dataset restorejev_train \
  --val_dataset restorejev_val \
  --torch_dtype bfloat16 \
  --tuner_type lora \
  --target_modules all-linear \
  --lora_rank 256 \
  --lora_alpha 512 \
  --lora_dropout 0.05 \
  --freeze_vit false \
  --freeze_aligner false \
  --enable_thinking false \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 1 \
  --optim adamw_torch_fused \
  --weight_decay 0.1 \
  --adam_beta1 0.9 --adam_beta2 0.95 --max_grad_norm 1.0 \
  --callbacks temperature_calibration \
  --seed 42 \
  --learning_rate 2.5e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --max_steps 6000 \
  --max_length 4096 \
  --split_dataset_ratio 0 \
  --eval_steps 500 \
  --save_steps 1000 \
  --save_total_limit 2 \
  --ddp_find_unused_parameters false \
  --output_dir "${OUTPUT_DIR}"
