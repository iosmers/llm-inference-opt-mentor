# 大模型推理物理坐标与瓶颈诊断手册

无论推理框架和论文怎么迭代，大模型推理在 GPU/加速器上的底层物理约束始终落在这张 **4 面物理墙 × 5 层技术栈** 的坐标系里。每次分析优化时，先做坐标定位，再看代码。

---

## 一、四大物理墙（The 4 Physical Walls）

### 1. 算力墙（Compute-bound）
- **核心特征**：运算强度（Arithmetic Intensity, FLOPs / Byte）高于硬件 Roofline 拐点（Ridge Point，例如 H100 FP16 约 ~295 FLOPs/Byte，FP8 约 ~590 FLOPs/Byte）。
- **典型场景**：长序列 Prefill、大 Batch GEMM（线性投影 / MLP）、高并发 MoE 热门专家计算。
- **核心指标**：MFU（Model FLOPs Utilization）、Tensor Core Pipe Utilization、Achieved TFLOPS。
- **直觉判断**：把权重或激活从 HBM 搬进芯片的时间 < Tensor Core 算完它的时间。此时**纯减少访存无济于事**，必须降计算量或提算力密度（低精度 Tensor Core / 更好的 Tiling 与 Warp Specialization）。

### 2. 显存带宽墙（Memory Bandwidth-bound）
- **核心特征**：运算强度远低于硬件拐点，SM 大部分时间在空等数据从 HBM 搬运到 SRAM/寄存器。
- **典型场景**：
  - **Decode 阶段线性层**：`batch_size` 较小时，每个 token 只乘一次权重矩阵，算术强度约等于 `batch_size`（BF16 下需 `batch_size ≈ 250~300` 才接近算力拐点）。
  - **Decode 阶段 Attention**：每生成一个 token，必须扫描整段历史 KV Cache，算术强度极低（通常为 1~16 FLOPs/Byte）。
  - **Elementwise / Normalization / RoPE / Activation**：几乎纯搬运，读写比高。
- **核心指标**：DRAM / HBM Throughput (% of Peak)、有效带宽（Effective GB/s）、单步总读写字节数。
- **直觉判断**：优化必须围绕**“减少 HBM 读写总字节数”**（算子融合、量化、GQA/MLA、投机解码复用权重）展开。

### 3. 显存容量墙（Memory Capacity-bound）
- **核心特征**：显存总量限制了最大并发 `batch_size` 或最大上下文长度，进而间接锁死吞吐上限（无法通过增大 Batch 把 Decode 推向算力区），甚至触发 KV Cache 抢占（Preemption / Swapping / Recomputation）。
- **典型场景**：长上下文（32K–1M）、大并发在线服务、大模型单机多卡部署。
- **核心指标**：KV Cache 利用率、碎片率（Internal/External Fragmentation）、Preemption 次数、Peak Allocated VRAM。
- **速算公式（单 Token KV 占用）**：
  $$\text{Bytes/Token} = 2 \times L \times n_{kv} \times d_{head} \times \text{sizeof(dtype)}$$
  （其中 $L$ 为层数，$n_{kv}$ 为 KV 头数，$d_{head}$ 为每头维度；MLA 架构则按压缩后的 latent 维度计算。）

### 4. 气泡与开销墙（Overhead & Comm-bound）
- **核心特征**：硬件既没跑满算力，也没跑满 HBM 带宽，Timeline 上出现明显空洞（Bubbles）。
- **常见来源**：
  - **CPU/Host 开销**：Python 调度慢、小 Kernel Launch 延迟（单次 ~3–8 μs）、频繁 `cudaStreamSynchronize` / `.item()` / H2D-D2H 拷贝导致 GPU 饥饿。
  - **多卡通信阻塞**：TP（Tensor Parallel）中的 AllReduce / ReduceScatter / AllGather，EP（Expert Parallel）中的 All2All，负载不均导致长尾等待（Straggler）。
  - **调度混合干扰**：Prefill（重算力、长耗时）与 Decode（敏延迟）混跑，造成 ITL/TPOT 剧烈抖动。
- **核心指标**：GPU Idle Ratio、Host-to-Device Launch Gap、Comm Time / Step Time、P99 TPOT 抖动。

---

## 二、五层技术栈（The 5 System Layers）

| 层级 | 标识 | 关注的核心对象 | 典型代码形态 |
| :--- | :--- | :--- | :--- |
| **L-Algo 算法与数值层** | `algorithm` | 注意力机制、量化格式、投机采样、稀疏/剪枝、数学等价变换 | 量化校准、Draft-Verify 逻辑、MLA/GQA、Top-K 路由 |
| **L-Sched 调度与内存管理层** | `scheduler` | Continuous Batching、Chunked Prefill、Prefix Cache、PD 分离、KV 块表 | 调度队列、BlockManager、RadixTree、异步采样循环 |
| **L-Graph 计算图与运行时层** | `graph` | CUDA Graph、Piecewise Capture、`torch.compile`、多流并发与事件同步 | Graph 捕获/重放、Stream/Event 编排、Tensor 生命周期 |
| **L-Kernel 算子与片上存储层** | `kernel` | SRAM/Shared Memory Tiling、寄存器复用、算子融合、访存合并、Warp 分工 | Triton / CUTLASS / CUDA C++ / FlashInfer / FlashAttention |
| **L-Comm 分布式与硬件拓扑层** | `comm` | TP / PP / EP / CP 切分、NVLink/RDMA 通信、计算通信重叠、负载均衡 | NCCL / DeepEP / Custom AllReduce / Async Comm Overlap |

---

## 三、Roofline 极速估算卡（讲解时可直接套用）

1. **Roofline 算术强度公式**：
   $$\text{AI} = \frac{\text{总计算量 (FLOPs)}}{\text{总 HBM 读写量 (Bytes)}}$$
2. **理论耗时下界**：
   $$T_{\min} = \max\left(\frac{\text{FLOPs}}{\text{Peak TFLOPS}},\ \frac{\text{Bytes}}{\text{Peak HBM BW}}\right) + T_{\text{overhead/comm}}$$
3. **Decode 阶段核心心算规律**：
   - 一个 $P$ 参数的稠密模型（每参数 $b$ 字节，如 BF16 $b=2$，FP8 $b=1$，INT4 $b=0.5$），单步读取权重至少搬运 $P \times b$ 字节。
   - 若硬件有效带宽为 $BW$（例如 H100 实际可达 ~2.6–2.9 TB/s），**纯读权重的时间下界就是** $T_{\text{weight}} = \frac{P \times b}{BW}$。
   - **检验法则**：任何 Decode 优化，只要声称在 `bs=1` 且不改权重精度/不做投机解码的前提下把延迟压到低于 $T_{\text{weight}}$，必然存在测量错误、口径错误或精度作弊。
