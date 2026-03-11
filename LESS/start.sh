#计时开始
start=$(date +%s.%N)

#计算训练集梯度
export CUDA_VISIBLE_DEVICES=5  #该less,只支持单卡，最好统一一下都跑一张卡
CKPT=60   

TRAINING_DATA_NAME=dolly  #这是训练集（15000条左右）：../data/train/processed/dolly/dolly_data.jsonl
TRAINING_DATA_FILE=../data/train/processed/dolly/dolly_data.jsonl # when changing data name, change the data path accordingly
GRADIENT_TYPE="adam"
MODEL_PATH=../out/llama2-7b-p0.05-lora-seed3/checkpoint-60
OUTPUT_PATH=../grads/llama2-7b-p0.05-lora-seed3/${TRAINING_DATA_NAME}-ckpt${CKPT}-${GRADIENT_TYPE}
DIMS="4096"

bash ./less/scripts/get_info/grad/get_train_lora_grads.sh "$TRAINING_DATA_FILE" "$MODEL_PATH" "$OUTPUT_PATH" "$DIMS" "$GRADIENT_TYPE"

#计算验证集梯度
CKPT=60
TASK=tydiqa   #这里默认的是这里的验证集：../data/eval/tydiqa/tydiqa-one-shot.json
MODEL_PATH=../out/llama2-7b-p0.05-lora-seed3/checkpoint-${CKPT}
OUTPUT_PATH=../grads/llama2-7b-p0.05-lora-seed3/${TASK}-ckpt${CKPT}-sgd
DATA_DIR=../data
DIMS="4096"

bash ./less/scripts/get_info/grad/get_eval_lora_grads.sh "$TASK" "$DATA_DIR" "$MODEL_PATH" "$OUTPUT_PATH" "$DIMS"


DIM=4096
GRADIENT_PATH=../grads/llama2-7b-p0.05-lora-seed3/dolly-ckpt60-adam/dim${DIM}
TRAIN_FILE_NAMES="dolly"
CKPTS="60"
CHECKPOINT_WEIGHTS="1"

VALIDATION_GRADIENT_PATH=../grads/llama2-7b-p0.05-lora-seed3/tydiqa-ckpt60-sgd/dim${DIM}
TARGET_TASK_NAMES="tydiqa"
SELECTED_DATA_OUTPUT_PATH="../selected_data"

bash ./less/scripts/data_selection/matching.sh "$GRADIENT_PATH" "$TRAIN_FILE_NAMES" "$CKPTS" "$CHECKPOINT_WEIGHTS" \
  "$VALIDATION_GRADIENT_PATH" "$TARGET_TASK_NAMES" "$SELECTED_DATA_OUTPUT_PATH"

#筛选
python3 -m less.data_selection.write_selected_data \
  --target_task_names "tydiqa" \
  --train_file_names "dolly" \
  --train_files ../data/train/processed/dolly/dolly_data.jsonl \
  --output_path "../selected_data" \
  --percentage 0.05     # 确定训练出的比例，x=percentage*总数

#计时结束
end=$(date +%s.%N)

python -c "print('耗时:', round($end - $start, 3), '秒')"