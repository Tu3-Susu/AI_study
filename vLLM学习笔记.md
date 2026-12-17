# vLLM 学习笔记：原理、部署形态与 Python 应用

> 一句话：vLLM = **PagedAttention**（省显存、消碎片）+ **Continuous Batching**（不让卡空转）+ **Chunked Prefill**（长 prompt 不阻塞别人）+ **前缀缓存**（公共前缀只算一次），对外统一暴露 OpenAI 兼容接口。

本文按「原理 → 部署 → 调用 → 调优」组织，配套 3 个可直接运行的 Python 脚本（见第 5 节）。

## 目录

- [1. 推理在算什么](#1-推理在算什么)
- [2. vLLM 的四个核心机制](#2-vllm-的四个核心机制)
- [3. 部署形态：混合 vs 分离](#3-部署形态混合-vs-分离)
- [4. 启动服务与参数速查](#4-启动服务与参数速查)
- [5. Python 应用](#5-python-应用)
- [6. 观测与调优](#6-观测与调优)
- [7. 附录](#7-附录)

---

## 1. 推理在算什么

### 1.1 一个 token 的计算过程

线性层把当前 token 投影成 q、k、v：

1. q 与当前及历史所有 token 的 k 做点积（Q·Kᵀ）；
2. 经 softmax 得到各 token 的注意力权重；
3. 按权重对各 token 的 v 加权求和；
4. 结果做残差、归一化，再进 MLP，输出下一个 token。

历史 token 的 k、v 每步都要用，但值不会变 —— 所以缓存起来（**KV cache**），不必重复计算。

### 1.2 两个阶段：Prefill 与 Decode

| 阶段 | 做什么 | 计算特征 | 瓶颈 | 关键指标 |
|---|---|---|---|---|
| **Prefill** | 一次性读入全部 prompt token，并行算出所有 KV | 大矩阵乘（GEMM），批越大越划算 | 算力（compute-bound） | **TTFT**（Time To First Token，首字延迟） |
| **Decode** | 自回归逐 token 生成，每步只算 1 个新 token | 每步都要搬全部权重 + 全部 KV | 显存带宽（memory-bound） | **ITL**（Inter-Token Latency，也叫 TPOT） |

> 注意：P、D 本身只是**阶段**。只有把它们拆到不同实例/机器上，才叫 **P 节点 / D 节点**。

### 1.3 KV cache 才是显存的主角

单个 token 的 KV 占用：

```
KV bytes/token = 2(K,V) × layers × kv_heads × head_dim × dtype_bytes
```

举例：32 层、GQA 8 个 KV 头、head_dim 128、FP16

```
2 × 32 × 8 × 128 × 2 B = 128 KiB / token
```

也就是说**一个请求 8K 上下文就要 1 GB 显存**，而且这只是 KV，不含权重。并发一上来，KV 立刻成为显存的主要消耗者 —— 这也是后面所有优化的出发点。

---

## 2. vLLM 的四个核心机制

### 2.1 PagedAttention：KV cache 分页管理

**问题**：传统实现为每个请求按 `max_model_len` 预留一整块**连续**显存。请求长短不一，于是内部碎片 + 外部碎片同时出现。PagedAttention 论文的统计是：现有系统有 **60%–80% 的 KV 显存被浪费，有效利用率常常只有 20%–40%**。

**方案**：借鉴操作系统虚拟内存分页

- KV cache 切成固定大小的 **block**，物理上可以不连续、按需分配；
- 每个序列维护一张 **block table**（逻辑块 → 物理块映射），寻址时查表；
- 不再预留整块空间，多请求按需取块；请求结束即回收。

```text
序列 A 的逻辑块:  [0] [1] [2]
                 ↓   ↓   ↓
物理块(不连续):  #7  #2  #9
序列 B 的逻辑块:  [0] [1]
                 ↓   ↓
物理块:          #2  #5     ← B 的前缀与 A 相同，直接共享 #2
```

**效果**：显存浪费降到 < 4%，同卡可承载的并发数成倍提升。

### 2.2 Continuous Batching：连续批处理

**问题**：静态批处理中，一个 batch 必须等最慢的请求结束才能接下一批。其余请求早已完成，卡只能空转。

**方案**：以**单个 decode step** 为单位重新组批（iteration-level scheduling）

- 新请求可以在下一步就加入 batch；
- 已生成结束的请求立即释放 block 并退出 batch；
- 能否接纳新请求，不看"上一批是否结束"，而看**剩余可用 KV block 数**与 `--max-num-seqs` 上限。

**副作用**：显存不足时会发生 **preemption（抢占）**，被抢占的序列需要重算或换出，日志里出现 `preempt` 就说明并发开太大了。

### 2.3 Chunked Prefill：预填充分块

**问题**：一个 32K 的长 prompt 做 Prefill 时会长时间占满算力，期间所有正在 Decode 的请求都被卡住，ITL 出现尖峰。

**方案**：把长 prompt 的 Prefill 切成多个 chunk，每个 step 只推进一个 chunk，剩余 token 预算留给 Decode 请求 —— 一个 batch 里同时有"部分 Prefill"和"多个 Decode"。

- 由 `--max-num-batched-tokens` 控制单 step 的 token 预算；
- vLLM V1 引擎**默认开启**，关闭用 `--no-enable-chunked-prefill`；
- 代价：长 prompt 自己的 TTFT 会略微变差（要分几步才能算完）。

### 2.4 Prefix Caching：前缀缓存

多个请求共享同一段前缀（系统提示词、few-shot 示例、长文档）时，按 block 内容哈希命中，直接复用已算好的 KV。

- V1 默认开启，关闭用 `--no-enable-prefix-caching`；
- 对 RAG、Agent 这类"固定系统提示 + 变化用户问题"的场景，TTFT 收益非常明显。

---

## 3. 部署形态：混合 vs 分离

### 3.1 总览对比

| 维度 | 混合部署（一体化） | 分离部署（PD 分离） |
|---|---|---|
| 实例形态 | 1 个实例同时做 P/D | P 池 + D 池，至少 2 个实例 |
| KV 传输 | 无 | 跨实例搬运（MooncakeConnectorV1 + RDMA） |
| 需要的组件 | 一条 `vllm serve` | P 脚本 + D 脚本 + 代理/路由 |
| TTFT | 与并发强相关，长 prompt 会排队 | 由 P 池容量决定，可独立扩容 |
| ITL | 受 Prefill 干扰（chunked prefill 可缓解） | 稳定，D 池不被 Prefill 打断 |
| 显存 | P/D 共享，需兼顾 | 两池各自按角色配置 |
| 复杂度/成本 | 低，单机即可落地 | 高，网络、代理、调参成本大 |
| 典型场景 | 中小并发、离线批处理、功能验证 | 长上下文、高并发、TTFT 与 ITL 双指标约束 |

选择建议：

- 先上**混合部署**跑通链路，用真实流量压出基线；
- 只有当「长 prompt 拉高 ITL」或「TTFT 不达标且 P 池需要独立扩容」时，才拆成**分离部署**。

### 3.2 混合部署（单机）

单实例内 P、D 共用一个调度器，靠 Continuous Batching + Chunked Prefill 混批。**不需要** `--kv-transfer-config`、DP 参数和代理。

```mermaid
flowchart LR
    C[客户端] -->|OpenAI 协议| S[单实例 vLLM]
    S --> P[Prefill 阶段]
    S --> D[Decode 阶段]
    P -.同一 batch 混排.-> D
```

**关键参数**

| 参数 | 作用 | 调大的影响 |
|---|---|---|
| `--max-num-batched-tokens` | 单 step 的 token 预算，混合部署最核心的旋钮 | 吞吐↑、TTFT↓，但 Decode 被挤占，ITL↑ |
| `--max-num-seqs` | 同时运行的序列上限 | 并发↑，但需与可用 KV block 匹配，超了触发抢占重算 |
| `--gpu-memory-utilization` | 单卡显存占用上限（决定 KV cache 空间） | 并发与上下文长度↑，但留给图模式/通信缓冲的空间↓ |
| `--no-enable-chunked-prefill` | 关闭分块预填充 | 关闭后长 prompt 会阻塞 Decode |
| `--no-enable-prefix-caching` | 关闭前缀缓存 | 关闭后公共前缀每次重算，TTFT 变差 |

**单机 8 卡启动脚本**

```shell
#!/bin/bash
# 单机 8 卡 PD 混合部署：一个实例内同时做 Prefill 与 Decode

rm -rf ~/ascend/log/*
rm -rf ./.torchair_cache/
rm -rf ./dynamo_*

nic_name="enp35s0f2"
local_ip=141.61.52.179
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export HCCL_IF_BASE_PORT=20000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=512
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export VLLM_USE_V1=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export ASCEND_GLOBAL_LOG_LEVEL=3
export VLLM_LOGGING_LEVEL=DEBUG

vllm serve /mnt/weight/Qwen3.5-397B-W8A8-MXFP8-FULL_QUANT \
  --host $local_ip \
  --port 30050 \
  --served-model-name qwen \
  --tensor-parallel-size 8 \
  --max-model-len 133120 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 20480 \
  --enable-chunked-prefill \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --quantization ascend \
  --enable-expert-parallel \
  --additional-config '{"recompute_scheduler_enable": true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  2>&1 | tee hybrid.log
```

> 单机 TP8 场景下不需要 `--data-parallel-*`、`--kv-transfer-config` 和代理。
> 显存放不下时，先降 `--gpu-memory-utilization` 或缩 `--max-model-len`，再考虑多机 DP 或分离部署。

### 3.3 分离部署（PD 分离）

P 池只做 Prefill，D 池只做 Decode，两池按业务比例独立扩缩容；代价是需要代理做路由，并把 P 算出的 KV cache 经高速网络搬到 D。

```mermaid
flowchart LR
    C[客户端] -->|请求| LB[代理 / 负载均衡 :8000]
    LB -->|prompt| P[P 节点 :30050<br/>kv_producer]
    P -->|首 token + 元信息| LB
    LB -->|续接请求| D[D 节点 :30060<br/>kv_consumer]
    P ==>|KV cache 点对点传输<br/>MooncakeConnectorV1 / RDMA| D
    D -->|token 流| LB
    LB -->|SSE 流| C
```

#### 3.3.1 公共环境变量（env.sh，两个节点共用）

```shell
#!/bin/bash
# 用法: source ./env.sh <本机IP>
local_ip=${1:?需要传入本机 IP}

nic_name="enp35s0f2"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export HCCL_IF_BASE_PORT=20000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=512
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export VLLM_USE_V1=1                  # MooncakeConnectorV1 属于 V1 引擎，两端必须一致
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export ASCEND_GLOBAL_LOG_LEVEL=3
export VLLM_LOGGING_LEVEL=DEBUG

rm -rf ~/ascend/log/*
rm -rf ./.torchair_cache/
rm -rf ./dynamo_*
```

#### 3.3.2 P 节点（Prefill，kv_producer）

```shell
#!/bin/bash
# P 节点

source ./env.sh 141.61.52.179

vllm serve /mnt/share/weight/Qwen3.5-397B-A17B-w4a4-mxfp \
  --host $local_ip \
  --port 30050 \
  --served-model-name qwen \
  --tensor-parallel-size 8 \
  --max-model-len 133120 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 20480 \
  --trust-remote-code \
  --gpu-memory-utilization 0.8 \
  --quantization ascend \
  --enable-expert-parallel \
  --enforce-eager \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --additional-config '{"recompute_scheduler_enable": true}' \
  --kv-transfer-config \
    '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_producer",
      "kv_port": "21000",
      "engine_id": "0",
      "kv_buffer_device": "npu",
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 8},
        "decode":  {"dp_size": 1, "tp_size": 8},
        "ascend_local_comm_res_path": "/etc/hixlep"
      }
    }' \
  2>&1 | tee prefill.log
```

#### 3.3.3 D 节点（Decode，kv_consumer）

```shell
#!/bin/bash
# D 节点

source ./env.sh 141.61.52.228

vllm serve /mnt/weight/Qwen3.5-397B-W8A8-MXFP8-FULL_QUANT \
  --host $local_ip \
  --port 30060 \
  --served-model-name qwen \
  --tensor-parallel-size 8 \
  --max-model-len 133120 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 20480 \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --quantization ascend \
  --enable-expert-parallel \
  --no-enable-prefix-caching \
  --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --additional-config '{"recompute_scheduler_enable": true, "enable_cpu_binding": true, "ascend_compilation_config": {"enable_npugraph_ex": false}}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --kv-transfer-config \
    '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_consumer",
      "kv_port": "27000",
      "engine_id": "1",
      "kv_buffer_device": "npu",
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 8},
        "decode":  {"dp_size": 1, "tp_size": 8},
        "ascend_local_comm_res_path": "/etc/hixlep"
      }
    }' \
  2>&1 | tee decode.log
```

#### 3.3.4 P / D 两端的差异（只有这几处不同）

| 项 | P 节点 | D 节点 |
|---|---|---|
| 端口 | `30050` | `30060` |
| 权重 | `Qwen3.5-397B-A17B-w4a4-mxfp`（偏算力） | `Qwen3.5-397B-W8A8-MXFP8-FULL_QUANT`（偏精度） |
| `kv_role` | `kv_producer` | `kv_consumer` |
| `kv_port` | `21000` | `27000` |
| `engine_id` | `0` | `1`（全局唯一） |
| `--max-num-seqs` | 32（P 吞吐优先） | 16（D 稳定优先） |
| `--gpu-memory-utilization` | 0.8 | 0.9 |
| 图模式 | `--enforce-eager`（方便排查） | `cudagraph_mode: FULL_DECODE_ONLY` |

#### 3.3.5 代理（必备，缺了没法对外服务）

只起 P、D 两个实例是不够的：客户端必须经过代理，由代理决定"谁做 Prefill、谁续 Decode"。用 vLLM 仓库自带示例脚本（脚本名与参数以所用版本的 `examples` 目录为准）：

```shell
python examples/online_serving/disaggregated_prefill/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8000 \
  --prefiller-hosts 141.61.52.179 \
  --prefiller-ports 30050 \
  --decoder-hosts 141.61.52.228 \
  --decoder-ports 30060
```

之后客户端只请求 `http://<代理IP>:8000`，不再直连 P/D。

#### 3.3.6 启动顺序与检查清单

```text
1) P 节点启动 → prefill.log 出现应用就绪
2) D 节点启动 → decode.log 出现应用就绪
3) 启动代理   → 8000 端口可访问
4) 打一条流式请求，确认能持续收到 token（说明 KV 搬运链路通了）
```

- [ ] 两端 `VLLM_USE_V1=1` 都开了（`MooncakeConnectorV1` 只能在 V1 引擎下工作，P 端跑 V0 无法与 D 端握手）
- [ ] 两端都设置了 `HCCL_IF_IP`，网卡名与实际网卡一致
- [ ] `engine_id` 全局唯一；`kv_connector_extra_config` 里的 `dp_size/tp_size` 与实际部署一致（否则 KV buffer 分配对不上）
- [ ] 同一台机器跑多个实例时，`--data-parallel-rpc-port`、`--port`、`kv_port` 全部不能冲突
- [ ] 两侧权重是同一模型的不同量化版本时，KV 维度一致才能搬运；但输出精度不同会有语义漂移风险，生产建议同版本
- [ ] P 端 `--enforce-eager` 只为排查方便，性能敏感时要和 D 端一样开图模式

### 3.4 分离部署下一条请求的完整链路

1. 客户端请求到**代理**，代理按策略（轮询 / 最短队列）挑一个 P 节点，把完整 prompt 发过去；
2. P 节点一次性处理全部 prompt token，算出 KV cache 并暂存，回传首 token 与元信息；
3. 代理挑一个 D 节点续接请求；D 节点通过 kv connector（RDMA/共享内存）把 P 侧 KV **点对点**拉到本地 —— 这一步不经过代理，也不经过调度器；
4. D 节点自回归解码，每步新生成 token 的 KV 只追加在 D 本地，**不回传 P**，直到 EOS 或达到 `--max-model-len`；
5. 代理把 token 流式返回客户端。

结论：**TTFT 由 P 池决定，ITL 由 D 池决定**，两池可独立扩缩容 —— 这就是分离部署的价值，也是它复杂的原因。

---

## 4. 启动服务与参数速查

### 4.1 入口的演进

| 入口 | 状态 | 说明 |
|---|---|---|
| `vllm serve <模型>` | **推荐** | CLI 入口，内部即 OpenAI 兼容服务 |
| `python -m vllm.entrypoints.openai.api_server` | 可用 | 等价写法，便于在 Python 环境里带参数启动 |
| `python -m vllm.entrypoints.api_server` | **已过时** | 只提供 `/generate` 等原生接口，**不兼容 OpenAI 协议** |

> 网上很多老教程还在用第三种，混用会出现"接口怎么都不对"的问题。

### 4.2 常用参数

| 参数 | 含义 |
|---|---|
| `--served-model-name` | 对外暴露的模型名，请求体 `model` 字段填这个（不填则等于权重路径） |
| `--max-model-len` | **上下文总长度**（prompt + 生成），不是"最大输出长度"；输出上限由请求里的 `max_tokens` 控制 |
| `--tensor-parallel-size` | TP 切分卡数（单机内切分） |
| `--data-parallel-size` / `-local` / `-start-rank` / `-rpc-port` | DP 切分（多机或多实例共享同一份权重） |
| `--gpu-memory-utilization` | 单卡显存占用比例上限（昇腾上同样作用于 NPU HBM），KV cache 大小由此推算 |
| `--max-num-seqs` | 同时在跑的序列数上限 |
| `--max-num-batched-tokens` | 单 step 的 token 预算 |
| `--quantization` | 量化方式；昇腾量化权重用 `ascend` |
| `--dtype` | 未量化时的权重/计算精度（`float16` / `bfloat16`）；开启量化后一般不必指定 |
| `--trust-remote-code` | 允许加载模型自带的建模代码 |
| `--enable-expert-parallel` | MoE 模型专家并行（EP） |
| `--additional-config` / `--compilation-config` | 昇腾侧扩展配置（重计算调度、图模式等） |

### 4.3 昇腾是怎么接进来的（vllm-ascend）

vLLM 把硬件相关的部分收敛到 `Platform` 抽象类（`vllm/platforms/interface.py`），官方内置 CUDA、ROCm、CPU、TPU、XPU 等实现。

第三方硬件**不需要改 vLLM 源码**：

1. 在自己的 Python 包里声明一个打包入口点（entry point），分组名 `vllm.platform_plugins`，指向平台类实现；
2. vLLM 运行期通过 `importlib.metadata` 读取所有已安装包声明的 entry points 完成发现；
3. 调用平台类的 `is_current_platform()`、`get_device_name()` 等接口判断当前硬件，命中即接管。

> 常见误解：以为"厂商往磁盘固定路径写注册文件、vLLM 编译时扫盘发现"。实际是 **entry points 机制**，没有任何扫盘动作。

vllm-ascend 就是这样一个插件包：`pip install vllm-ascend` 后由 vLLM 自动发现，接管昇腾上的显存管理、算子下发与图模式执行。

---

## 5. Python 应用

配套脚本放在 `examples/` 目录，三个文件分别覆盖「在线调用 / 离线推理 / 指标观测」：

| 脚本 | 用途 | 依赖 |
|---|---|---|
| [`examples/vllm_openai_client.py`](examples/vllm_openai_client.py) | 在线调用：普通对话、流式、并发批量压测 | `openai` |
| [`examples/vllm_offline_infer.py`](examples/vllm_offline_infer.py) | 离线批量推理：进程内直接加载模型，不启服务 | `vllm` |
| [`examples/vllm_metrics.py`](examples/vllm_metrics.py) | 抓取 `/metrics`，解析 TTFT/ITL/排队数/KV 占用 | 无（标准库） |

### 5.1 准备

```shell
pip install openai
# 服务侧（先在另一台机器或另一个进程起服务）
vllm serve /path/to/model --served-model-name qwen --port 8000
```

### 5.2 在线调用要点

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")  # 未开鉴权时任意非空串

resp = client.chat.completions.create(
    model="qwen",                       # 必须与 --served-model-name 一致
    messages=[{"role": "user", "content": "用三句话解释 PagedAttention"}],
    max_tokens=256,
    temperature=0.7,
)
print(resp.choices[0].message.content)
print(resp.usage)                       # prompt / completion tokens
```

流式时打开 `stream=True`，并加 `stream_options={"include_usage": True}` 才能在最后一个 chunk 拿到 usage：

```python
for chunk in client.chat.completions.create(..., stream=True,
                                            stream_options={"include_usage": True}):
    delta = chunk.choices[0].delta.content if chunk.choices else None
    if delta:
        print(delta, end="", flush=True)
```

### 5.3 离线推理要点

不需要起服务，进程内直接跑，适合「一次性处理几万条数据」的批处理任务：

```python
from vllm import LLM, SamplingParams

llm = LLM(model="/path/to/model", tensor_parallel_size=8,
          max_model_len=8192, gpu_memory_utilization=0.9)
params = SamplingParams(temperature=0.7, max_tokens=256)
outs = llm.generate(["第一个问题", "第二个问题"], params)
for o in outs:
    print(o.outputs[0].text)
```

> **互斥提醒**：离线推理会独占显存，和同一批卡上的在线服务**不能同时跑**，否则 OOM。

### 5.4 推荐调用姿势

- **超时与重试**：`timeout=120`，对 429/5xx 用指数退避重试 2–3 次；流式中断不要重跑整条请求，从头开始会浪费一次 Prefill。
- **并发控制**：客户端并发不要超过服务端 `--max-num-seqs`，超了只会堆在 `num_requests_waiting` 里，TTFT 反而变差。
- **长文本**：单请求超过 `--max-model-len` 会直接 400，提前在客户端截断或分片。
- **采样参数**：批处理场景 `temperature=0` 便于复现，`top_p`、`repetition_penalty` 按模型建议来。

---

## 6. 观测与调优

### 6.1 关键指标

| 指标（Prometheus） | 含义 |
|---|---|
| `vllm:time_to_first_token_seconds` | TTFT 直方图（用 `_sum/_count` 算均值） |
| `vllm:inter_token_latency_seconds` | ITL（部分版本无此项，用 e2e 与输出长度估算） |
| `vllm:e2e_request_latency_seconds` | 端到端时延 |
| `vllm:num_requests_running` | 正在跑的请求数 |
| `vllm:num_requests_waiting` | 排队等待的请求数（长期 > 0 说明并发打满了） |
| `vllm:kv_cache_usage_perc` | KV 显存占用率（老版本名为 `vllm:gpu_cache_usage_perc`） |

### 6.2 现象 → 对策

| 现象 | 原因 | 对策 |
|---|---|---|
| ITL 抖动大、偶发尖峰 | 长 prompt 的 Prefill 抢占算力 | 调小 `--max-num-batched-tokens`；确认 chunked prefill 开启；或把长 prompt 流量拆到 P 池 |
| TTFT 偏高 | 排队 / 预算太小 / 前缀未缓存 | 调大 `--max-num-batched-tokens`、提高 `--gpu-memory-utilization`、开启前缀缓存 |
| 吞吐上不去 | 并发不足或频繁抢占 | 看 `num_requests_waiting`；日志出现 `preempt` 说明 KV 不够，降 `--max-num-seqs` 或缩 `--max-model-len` |
| 显存 OOM | KV cache 需求超过 `--gpu-memory-utilization` 预算 | 降并发、缩上下文、增卡（TP/DP） |
| 同一前缀重复计算 | 前缀缓存被关或哈希未命中 | 检查是否加了 `--no-enable-prefix-caching`；把公共提示词放到最前面且保持不变 |

### 6.3 常见报错

| 报错 | 原因 |
|---|---|
| `maximum context length ... but got ...` | 请求长度超过 `--max-model-len` |
| `No available memory for the cache blocks` | `--gpu-memory-utilization` 太高或 `--max-model-len` 太大，KV 分不到 block |
| `model is not supported` / 加载失败 | 权重与 `--quantization` 不匹配，或缺少 `--trust-remote-code` |
| 分离部署只返回首 token | 代理没起，或 KV 搬运链路（`kv_port`、HCCL 网卡）不通 |
| P 端日志报 connector 不匹配 | P 端没开 V1 引擎（`VLLM_USE_V1=1`） |

---

## 7. 附录

### 7.1 术语

| 缩写 | 全称 | 含义 |
|---|---|---|
| TTFT | Time To First Token | 首字延迟，Prefill 的性能体现 |
| ITL / TPOT | Inter-Token Latency / Time Per Output Token | 相邻 token 间隔，Decode 的性能体现 |
| TP | Tensor Parallel | 张量并行，单机内把权重切到多卡 |
| DP | Data Parallel | 数据并行，多实例各持一份权重分担请求 |
| EP | Expert Parallel | 专家并行，MoE 模型按专家切分 |
| P / D | Prefill / Decode | 预填充阶段 / 解码阶段 |

### 7.2 混合部署 vs 分离部署：一页纸选择

```text
单机、并发不高、先跑通        → 混合部署，调 --max-num-batched-tokens
长上下文 + 高并发 + ITL 要稳   → 分离部署，P 池 / D 池按流量比例配卡
只有 TTFT 不达标               → 先加 P 池，D 池不动
只有 ITL 抖动                  → 先开 chunked prefill / 降 batched tokens，再考虑拆 D
```

### 7.3 参考

- PagedAttention / vLLM 论文：*Efficient Memory Management for Large Language Model Serving with PagedAttention*（SOSP 2023）
- vLLM 官方文档：`docs.vllm.ai`
- vllm-ascend 仓库：`github.com/vllm-project/vllm-ascend`
