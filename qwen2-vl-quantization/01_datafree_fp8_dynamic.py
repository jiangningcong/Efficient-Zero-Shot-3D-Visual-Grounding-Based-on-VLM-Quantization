# 01_datafree_fp8_dynamic.py
import os
os.environ["OMP_NUM_THREADS"] = "1"
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from compressed_tensors.offload import load_offloaded_model
from llmcompressor import model_free_ptq
LOCAL_MODEL_PATH = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-Instruct"
SAVE_DIR = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-FP8-Dynamic"


def main():
    print(f"========== 正在进行无数据 FP8 动态量化 (model_free_ptq) ==========")
    

    model_free_ptq(
        model_stub=LOCAL_MODEL_PATH,
        save_directory=SAVE_DIR,
        scheme="FP8_DYNAMIC",

        ignore=["lm_head", "re:.*visual.*", "re:.*embed.*", "re:.*norm.*"],
        max_workers=4,
        device="cuda:0"
    
    print(f"量化完成，模型已保存至: {SAVE_DIR}")

if __name__ == "__main__":
    main()