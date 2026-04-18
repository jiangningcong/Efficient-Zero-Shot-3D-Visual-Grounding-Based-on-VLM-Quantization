# 02_datafree_rtn_w4a16.py
import os
os.environ["OMP_NUM_THREADS"] = "1"

from llmcompressor import model_free_ptq

LOCAL_MODEL_PATH = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-Instruct"
SAVE_DIR = "/root/autodl-tmp/llm-Q/Qwen2-VL-7B-W4A16-RTN"

def main():
    print(f"========== 正在进行无数据 RTN W4A16 量化 (model_free_ptq) ==========")
    

    model_free_ptq(
        model_stub=LOCAL_MODEL_PATH,
        save_directory=SAVE_DIR,
        scheme="W4A16",

        ignore=["lm_head", "re:.*visual.*", "re:.*embed.*", "re:.*norm.*"],
        max_workers=4,
        device="cuda:0"
    )
    
    print(f"量化完成，模型已保存至: {SAVE_DIR}")

if __name__ == "__main__":
    main()