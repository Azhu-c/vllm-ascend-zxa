#!/usr/bin/env python3
"""Create a seeded long-output workload or a short launch check dataset."""
import argparse
import json
import random
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, help="可选，每行含 prompt 的短输入 JSONL")
parser.add_argument("--count", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--quick", action="store_true", help="短输出流程检查")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
n = args.count
if n <= 0 or (not args.quick and n % 100):
    parser.error("长尾数据条数应为 100 的正整数倍，quick 模式只要求正整数")
rng = random.Random(args.seed)
prompts = []
if args.source:
    with args.source.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            prompt = json.loads(line)["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                parser.error("prompt 必须为非空字符串")
            prompts.append(prompt)
            if len(prompts) == n:
                break
    if len(prompts) < n:
        parser.error("源数据不足，不重复补齐")
else:
    prompts = [f"题号 {i:06d}。请分步骤计算 {10000+i} 乘以 {71+i%29}，并说明如何验算。" for i in range(n)]
groups = [(n,16,48)] if args.quick else [(n*90//100,128,512),(n*9//100,1024,2048),(n//100,4096,8192)]
lengths = [rng.randint(lo,hi) for size,lo,hi in groups for _ in range(size)]
rng.shuffle(lengths)
with args.output.open("x",encoding="utf-8") as f:
    for prompt,length in zip(prompts,lengths):
        f.write(json.dumps(dict(prompt=prompt,output_tokens=length),ensure_ascii=False)+"\n")
print(f"{args.output} 共 {n} 条，目标输出合计 {sum(lengths)} tokens，各组 (数量, 下限, 上限) {groups}")
