#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vLLM 离线批量推理示例：进程内直接加载模型，不启动 HTTP 服务。

适用场景：一次性处理大规模数据集、离线评测、效果回归。
注意：会独占显存，不要和同一批卡上的在线服务同时运行。

用法：
    # 指令模型（自动套用 chat template）
    python vllm_offline_infer.py --model /path/to/model --tp 8 --chat \
        --prompts-file prompts.txt --max-tokens 256

    # 基座模型（直接续写）
    python vllm_offline_infer.py --model /path/to/model --tp 8 \
        --prompts "介绍一下 vLLM" "PagedAttention 解决了什么问题" \
        --output result.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="vLLM 离线批量推理")
    parser.add_argument("--model", required=True, help="本地权重路径或 HF 仓库名")
    parser.add_argument("--tp", type=int, default=1, help="tensor parallel 卡数")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--quantization", default=None, help="昇腾量化权重填 ascend，其它如 awq/gptq")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 便于复现")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--chat", action="store_true", help="按对话格式处理（自动套 chat template）")
    parser.add_argument("--system", default=None, help="配合 --chat 使用的系统提示词")
    parser.add_argument("--prompts", nargs="*", default=None, help="命令行直接给提示词")
    parser.add_argument("--prompts-file", default=None, help="一行一条提示词的文本文件")
    parser.add_argument("--output", default=None, help="结果写入 jsonl 文件")
    return parser


def load_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = []
    if args.prompts_file:
        text = Path(args.prompts_file).read_text(encoding="utf-8")
        prompts.extend(line.strip() for line in text.splitlines() if line.strip())
    if args.prompts:
        prompts.extend(args.prompts)
    if not prompts:
        raise SystemExit("请用 --prompts 或 --prompts-file 提供至少一条提示词")
    return prompts


def main() -> None:
    args = build_parser().parse_args()
    prompts = load_prompts(args)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        quantization=args.quantization,
        trust_remote_code=True,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    start = time.perf_counter()
    if args.chat:
        conversations = []
        for prompt in prompts:
            messages = []
            if args.system:
                messages.append({"role": "system", "content": args.system})
            messages.append({"role": "user", "content": prompt})
            conversations.append(messages)
        outputs = llm.chat(conversations, sampling)
    else:
        outputs = llm.generate(prompts, sampling)
    cost = time.perf_counter() - start

    total_tokens = 0
    records = []
    for prompt, out in zip(prompts, outputs):
        text = out.outputs[0].text.strip()
        token_ids = out.outputs[0].token_ids
        total_tokens += len(token_ids)
        records.append({"prompt": prompt, "output": text, "tokens": len(token_ids)})
        print(f"### {prompt}")
        print(text)
        print()

    print("=" * 60)
    print(f"共 {len(records)} 条 | 输出 {total_tokens} tok | 耗时 {cost:.2f}s | 吞吐 {total_tokens / cost:.1f} tok/s")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"结果已写入 {args.output}")


if __name__ == "__main__":
    main()
