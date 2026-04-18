# 05_benchmark_metrics.py
import time
import argparse
import torch
from vllm import LLM, SamplingParams
import os
# 强制在代码内部也设置环境变量
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
def get_dir_size(path):
    import os
    total_size = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)
    return total_size / (1024 ** 3)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    args = parser.parse_args()

    print(f"\n[{args.model}] 性能评测开始...")
    

    try:
        disk_size = get_dir_size(args.model)
    except:
        disk_size = 0.0


    llm = LLM(model=args.model, max_model_len=4096, enforce_eager=False, trust_remote_code=True)
    
    sampling_params = SamplingParams(max_tokens=256, temperature=0.0)
    
    # 模拟 10 个纯文本 Prompt (用于评估文本解码器的延迟和吞吐)
    prompts =["Please summarize the history of machine learning in 300 words."] * 10
    

    llm.generate(prompts[:2], sampling_params, use_tqdm=False)
    

    start_time = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    total_generated_tokens = sum(len(out.outputs[0].token_ids) for out in outputs)
    

    throughput = total_generated_tokens / total_time
    avg_latency_per_req = total_time / len(prompts)
    
    print("-" * 40)
    print(f"评估结果: {args.model}")
    print(f"硬盘/显存粗略占用: {disk_size:.2f} GB")
    print(f"总计生成 Tokens: {total_generated_tokens}")
    print(f"总耗时: {total_time:.4f} s")
    print(f"平均每请求耗时: {avg_latency_per_req:.4f} s")
    print(f"解码吞吐量 (Throughput): {throughput:.2f} tokens/s")
    print("-" * 40)
    

    del llm
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()