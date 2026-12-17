#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vLLM 指标观测：抓取 /metrics 并解析出 TTFT / ITL / 排队数 / KV 占用。

只依赖标准库，可在任意机器上对远端服务执行。

用法：
    python vllm_metrics.py --url http://127.0.0.1:8000/metrics
    python vllm_metrics.py --url http://<代理IP>:8000/metrics --watch 5
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.request

# 指标名 -> 中文说明；同一语义的新旧命名放在同一个元组里，按顺序取第一个存在的
GAUGES = [
    (("vllm:num_requests_running",), "正在运行请求数", ""),
    (("vllm:num_requests_waiting",), "排队等待请求数", ""),
    (("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"), "KV cache 占用", "%"),
    (("vllm:num_requests_swapped",), "被换出的请求数（老版本）", ""),
]

HISTOGRAMS = [
    (("vllm:time_to_first_token_seconds",), "TTFT 均值"),
    (("vllm:inter_token_latency_seconds",), "ITL 均值"),
    (("vllm:e2e_request_latency_seconds",), "端到端时延均值"),
    (("vllm:request_prompt_tokens",), "单请求 prompt token 均值"),
    (("vllm:request_generation_tokens",), "单请求生成 token 均值"),
]

LINE_RE = re.compile(r"^(?P<name>[a-zA-Z0-9_:]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[^\s]+)$")


def fetch(url: str, timeout: float) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse(text: str) -> dict[str, float]:
    """把 Prometheus 文本格式聚合成 {指标名: 数值}，忽略标签维度。"""
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = LINE_RE.match(line)
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        name = match.group("name")
        totals[name] = totals.get(name, 0.0) + value
    return totals


def pick(totals: dict[str, float], names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in totals:
            return totals[name]
    return None


def histogram_avg(totals: dict[str, float], base: str) -> float | None:
    total = totals.get(base + "_sum")
    count = totals.get(base + "_count")
    if total is None or not count:
        return None
    return total / count


def render(totals: dict[str, float]) -> str:
    lines = ["-" * 46]

    for names, label, unit in GAUGES:
        value = pick(totals, names)
        if value is None:
            continue
        # kv_cache_usage_perc 名为 perc，实际取值是 0~1 的比例
        shown = f"{value * 100:.1f}%" if unit == "%" else f"{value:.0f}"
        lines.append(f"{label}: {shown}")

    for names, label in HISTOGRAMS:
        base = next((n for n in names if n + "_count" in totals), None)
        if base is None:
            continue
        avg = histogram_avg(totals, base)
        if avg is None:
            continue
        if "seconds" in base:
            lines.append(f"{label}: {avg * 1000:.1f}ms")
        else:
            lines.append(f"{label}: {avg:.1f}")

    running = pick(totals, ("vllm:num_requests_running",)) or 0.0
    waiting = pick(totals, ("vllm:num_requests_waiting",)) or 0.0
    lines.append("-" * 46)
    if waiting > 0 and running > 0:
        lines.append(f"提示：排队 {waiting:.0f} 个请求，说明并发已打满，TTFT 会被拉高")
    elif running == 0 and waiting == 0:
        lines.append("提示：当前无请求，指标为空时先发几条请求再看")
    else:
        lines.append("提示：无排队，服务余量充足")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM /metrics 观测")
    parser.add_argument("--url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--watch", type=float, default=0, help="大于 0 时按该间隔持续刷新（秒）")
    args = parser.parse_args()

    while True:
        try:
            totals = parse(fetch(args.url, args.timeout))
        except Exception as exc:  # 网络异常时只提示，不中断 watch
            print(f"[{time.strftime('%H:%M:%S')}] 抓取失败: {exc}")
        else:
            if args.watch > 0:
                print(f"[{time.strftime('%H:%M:%S')}] {args.url}")
            print(render(totals))

        if args.watch <= 0:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
