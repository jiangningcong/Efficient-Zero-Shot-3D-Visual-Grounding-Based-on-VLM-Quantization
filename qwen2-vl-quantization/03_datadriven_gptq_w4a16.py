# 03_datadriven_gptq_w4a16.py
import os
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from compressed_tensors.offload import load_offloaded_model
from transformers import AutoModelForCausalLM, AutoTokenizer
# 1. 定义本地文件路径
LOCAL_MODEL_PATH = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-Instruct"
LOCAL_DATASET_PATH = "/root/autodl-tmp/llm-Q/wikitext-2-raw-v1/wikitext-2-raw-v1"
SAVE_DIR = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-W4A16-GPTQ"

def main():
    print("========== 正在进行 GPTQ W4A16 量化 ==========")
    


    print(f"正在加载本地模型: {LOCAL_MODEL_PATH}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
            LOCAL_MODEL_PATH, 
            # device_map={"": "cuda:0"},
            dtype="auto"
        )
    processor = AutoProcessor.from_pretrained(LOCAL_MODEL_PATH)


    print(f"正在加载本地校准数据集: {LOCAL_DATASET_PATH}")

    ds = load_dataset(LOCAL_DATASET_PATH, split="train")


    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",

        ignore=["lm_head", "re:.*visual.*", "re:.*embed.*", "re:.*norm.*"]
    )


    oneshot(
        model=model,
        processor=processor,
        dataset=ds,
        text_column="text",
        num_calibration_samples=256,
        max_seq_length=2048,
        recipe=recipe,
        # output_dir=SAVE_DIR
    )
    model.save_pretrained(
        SAVE_DIR,
        save_compressed=True
    )
    processor.save_pretrained(SAVE_DIR)
    print(f"\n GPTQ 量化完成，模型已成功保存至: {SAVE_DIR}")

if __name__ == "__main__":
    main()