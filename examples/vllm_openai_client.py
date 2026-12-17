#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vLLM 在线调用示例（OpenAI 兼容接口）。

前置：
    pip install openai
    vllm serve /path/to/model --served-model-name qwen --port 8000

用法：
    python vllm_openai_client.py list-models
    python vllm_openai_client.py chat   --prompt "用三句话解释 PagedAttention"
    python vllm_openai_client.py stream --prompt "讲讲 chunked prefill" --max-tokens 256
    python vllm_openai_client.py batch  --num-prompts 32 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

from openai import AsyncOpenAI, OpenAI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="vLLM OpenAI 兼容接口调用示例")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="服务地址（注意带 /v1）")
    parser.add_argument("--api-key", default="EMPTY", help="未开启鉴权时任意非空字符串即可")
    parser.add_argument("--model", default="qwen", help="必须与 --served-model-name 一致")
    parser.add_argument("--timeout", type=float, default=120.0, help="单请求超时（秒）")

    sub = parser.add_subparsers(dest="cmd", required=True)

    chat = sub.add_parser("chat", help="非流式对话")
    chat.add_argument("--prompt", default="用三句话解释 PagedAttention")
    chat.add_argument("--max-tokens", type=int, default=256)

    stream = sub.add_parser("stream", help="流式对话，统计 TTFT 与 ITL")
    stream.add_argument("--prompt", default="写一段话介绍 vLLM 的连续批处理")
    stream.add_argument("--max-tokens", type=int, default=256)

    batch = sub.add_parser("batch", help="并发批量请求，统计 TTFT / ITL / 吞吐")
    batch.add_argument("--num-prompts", type=int, default=32)
    batch.add_argument("--concurrency", type=int, default=8, help="建议不超过服务端 --max-num-seqs")
    batch.add_argument("--max-tokens", type=int, default=128)

    sub.add_parser("list-models", help="列出服务端已加载的模型")
    return parser


def make_client(args: argparse.Namespace) -> OpenAI:
    return OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)


def make_async_client(args: argparse.Namespace) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)


def print_stats(name: str, values: list[float]) -> None:
    """打印一组延迟样本（毫秒）的均值 / p50 / p95 / 最大值。"""
    if not values:
        return
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    print(
        f"{name}: 均值 {statistics.mean(values):.1f}ms | "
        f"p50 {statistics.median(values):.1f}ms | p95 {p95:.1f}ms | max {max(values):.1f}ms"
    )


def cmd_list_models(args: argparse.Namespace) -> None:
    for model in make_client(args).models.list().data:
        print(model.id)


def cmd_chat(args: argparse.Namespace) -> None:
    client = make_client(args)
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=0.7,
    )
    cost = time.perf_counter() - start

    usage = resp.usage
    print(resp.choices[0].message.content)
    print("-" * 60)
    print(
        f"总耗时 {cost:.2f}s | prompt {usage.prompt_tokens} tok | "
        f"completion {usage.completion_tokens} tok | "
        f"解码速率 {usage.completion_tokens / cost:.1f} tok/s"
    )


def cmd_stream(args: argparse.Namespace) -> None:
    client = make_client(args)
    start = time.perf_counter()
    ttft = None
    arrivals: list[float] = []
    pieces: list[str] = []

    stream = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        max_tokens=args.max_tokens,
        temperature=0.7,
        stream=True,
        # 让服务端在最后一个 chunk 里附带 usage
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            now = time.perf_counter()
            if ttft is None:
                ttft = now - start
            arrivals.append(now)
            pieces.append(chunk.choices[0].delta.content)

    total = time.perf_counter() - start
    print("".join(pieces))
    print("-" * 60)
    print(f"TTFT {(ttft or 0) * 1000:.0f}ms | 总耗时 {total:.2f}s | 首个 token 之后共 {max(0, len(arrivals) - 1)} 个间隔")
    if len(arrivals) > 1:
        print_stats("ITL", [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])])


async def _one_request(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
    semaphore: asyncio.Semaphore,
) -> tuple[float, float, int]:
    """发一条流式请求，返回 (TTFT 秒, 总耗时 秒, 输出 token 数)。"""
    async with semaphore:
        start = time.perf_counter()
        ttft = None
        count = 0
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.7,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - start
                count += 1
        return ttft or 0.0, time.perf_counter() - start, count


async def _batch(args: argparse.Namespace) -> None:
    client = make_async_client(args)
    semaphore = asyncio.Semaphore(args.concurrency)
    prompts = [f"第 {i} 个请求：用一句话说明什么是 KV cache。" for i in range(args.num_prompts)]

    start = time.perf_counter()
    results = await asyncio.gather(
        *(_one_request(client, args.model, p, args.max_tokens, semaphore) for p in prompts)
    )
    wall = time.perf_counter() - start
    await client.close()

    ttfts = [r[0] * 1000 for r in results]
    total_tokens = sum(r[2] for r in results)
    print(f"并发 {args.concurrency} | 请求 {args.num_prompts} | 总墙钟 {wall:.2f}s")
    print_stats("TTFT", ttfts)
    print_stats("端到端", [r[1] * 1000 for r in results])
    print(f"吞吐 {total_tokens / wall:.1f} tok/s（输出 token）")


def main() -> None:
    args = build_parser().parse_args()

    if args.cmd == "list-models":
        cmd_list_models(args)
    elif args.cmd == "chat":
        cmd_chat(args)
    elif args.cmd == "stream":
        cmd_stream(args)
    else:
        asyncio.run(_batch(args))


if __name__ == "__main__":
    main()
