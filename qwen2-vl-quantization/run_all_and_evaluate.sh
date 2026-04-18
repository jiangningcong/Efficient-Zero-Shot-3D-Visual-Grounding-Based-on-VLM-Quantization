#!/bin/bash


export HF_ENDPOINT=https://hf-mirror.com

unset OMP_NUM_THREADS
unset MKL_NUM_THREADS
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4


export PYTHONWARNINGS="ignore"

python 01_datafree_fp8_dynamic.py
python 02_datafree_rtn_w4a16.py
python 03_datadriven_gptq_w4a16.py
python 04_datadriven_awq_w4a16.py


MODELS=(
     "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-Instruct"
     "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-FP8-Dynamic"
     "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-W4A16-RTN"
     "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-W4A16-GPTQ"
     "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-W4A16-AWQ"
     
)

echo "=========================================================="
echo "          开始进行 PPL(困惑度) 与 Latency(延迟) 测试      "
echo "=========================================================="

for MODEL in "${MODELS[@]}"; do
    echo "======================================"
    echo "正在评测模型: $MODEL"
    echo "======================================"
    
    
    lm_eval \
        --model vllm \
        --model_args pretrained=$MODEL,max_model_len=1024,add_bos_token=True \
        --tasks wikitext \
        --batch_size 4 \
        # --limit 200
        
    # 评测 Latency/Memory 
    python 05_benchmark_metrics.py --model $MODEL

    echo -e "\n"
done