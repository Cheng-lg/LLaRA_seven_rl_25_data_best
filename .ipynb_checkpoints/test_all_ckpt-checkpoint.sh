#!/bin/bash

# ================= 配置区域 =================
# Checkpoint 所在的文件夹
# CKPT_DIR="./checkpoints/movielens_rq_scratch_full"
CKPT_DIR="./checkpoints/movielens_six_freezelora_pro_emb_save_full_data"
# 结果保存的文件
RESULT_FILE="movielens_six_freezelora_pro_emb_save_full_data.txt"
# LLM 路径 (保持和你训练时一致)
LLM_PATH="../llama"
# ===========================================

# 1. 准备工作
echo "========================================================" > "$RESULT_FILE"
echo "🚀 Starting Batch Test for Checkpoints in: $CKPT_DIR" | tee -a "$RESULT_FILE"
echo "📅 Date: $(date)" >> "$RESULT_FILE"
echo "========================================================" >> "$RESULT_FILE"
# 打印表头
printf "%-35s | %-10s | %-10s | %-10s\n" "Checkpoint Name" "Metric" "Test HR@1" "Valid Ratio" | tee -a "$RESULT_FILE"
echo "--------------------------------------------------------------------------------" | tee -a "$RESULT_FILE"

# 2. 遍历所有 .ckpt 文件 (按版本号排序，这样 epoch 0, 1, 2... 顺序排列)
for ckpt_path in $(ls "$CKPT_DIR"/*.ckpt | sort -V); do
    
    ckpt_name=$(basename "$ckpt_path")
    echo "▶️  Testing: $ckpt_name ..."

    # 3. 运行测试命令 (捕获输出)
    # 注意：这里使用了 grep 来过滤日志，只保留最后的结果部分
    output=$(python main.py \
        --mode test \
        --batch_size 8 \
        --dataset movielens_data \
        --data_dir data/ref/movielens \
        --cans_num 20 \
        --prompt_path ./prompt/movie.txt \
        --rec_embed SASRec \
        --llm_tuning lora \
        --llm_path "$LLM_PATH" \
        --rec_model_path ./rec_model/movielens.pt \
        --ckpt_path "$ckpt_path" \
        --output_dir "./output/movielens_six_freezelora_pro_emb_save_full_data/" \
        2>&1)

    # 4. 提取指标 (使用 awk/grep 从日志中抓取数字)
    # 假设日志格式包含: test_metric, test_hr, test_prediction_valid
    
    # 提取 test_hr (通常日志里写的是 test_hr)
    hr=$(echo "$output" | grep -oP "(?<=test_hr)[[:space:]]+[0-9.]+" | tail -1 | awk '{print $1}')
    if [ -z "$hr" ]; then hr="N/A"; fi

    # 提取 prediction_valid
    valid=$(echo "$output" | grep -oP "(?<=test_prediction_valid)[[:space:]]+[0-9.]+" | tail -1 | awk '{print $1}')
    if [ -z "$valid" ]; then valid="N/A"; fi

    # 提取 metric
    metric=$(echo "$output" | grep -oP "(?<=metric)[[:space:]]+[0-9.]+" | tail -1 | awk '{print $1}')
    if [ -z "$metric" ]; then metric="N/A"; fi

    # 5. 输出并写入文件
    printf "%-35s | %-10s | %-10s | %-10s\n" "$ckpt_name" "$metric" "$hr" "$valid" | tee -a "$RESULT_FILE"

done

echo "========================================================" >> "$RESULT_FILE"
echo "✅ All Done! Check results in: $RESULT_FILE"