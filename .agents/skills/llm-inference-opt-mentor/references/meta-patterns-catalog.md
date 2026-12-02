# 大模型推理 16 个核心优化元模式速查表

大模型推理领域看似每天都有新论文、新 PR，但 90% 以上的底层优化本质上都属于这 **16 个元模式（Meta-Patterns）** 及其组合。每次分析 AI 的改动时，将其映射到下表中的具体编号，帮助人类迅速完成模式识别。

---

## A. 击穿显存带宽墙（Memory BW-bound）

| 编号 | 元模式名称 | 一句话物理原理 | 代表技术 / 实践 | 常见退化边界与代价 |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | **算子融合（Kernel Fusion）** | 将多步中间结果留在寄存器/SRAM 中直接消费，砍掉中间 Tensor 的 HBM 写回与重读 | Fused RMSNorm+Residual、Fused RoPE+KV Write、FlashAttention、SwiGLU Fusion | 寄存器压力过大导致 Register Spilling 或 Occupancy 骤降；代码复用性变差 |
| **M2** | **权重量化压缩（Weight Quantization）** | 降低单参数比特数（16→8/4 bit），等比例削减 Decode 权重访存量 | W4A16 (AWQ/GPTQ/Marlin)、W8A8 (SmoothQuant/FP8)、FP4 | 反量化计算开销在极高算力受限区抵消收益；敏感层掉精度 |
| **M3** | **KV 访存压缩与稀疏（KV Compression）** | 减少每个历史 Token 在 Attention 阶段需要搬运的字节数或扫描长度 | FP8/INT8 KV Cache、MLA（低秩潜空间）、GQA、Sparse/Sliding Window Attention | 长尾检索/大海捞针任务精度退化；稀疏索引本身有额外开销 |
| **M4** | **投机解码 / 多 Token 验证（Speculative Decoding）** | 用廉价猜测一次喂给大模型验证 $K$ 个 Token，把访存受限的 `bs=1` 抬升为并行验证，摊薄单次权重读取成本 | Draft Model、EAGLE / Medusa、MTP（Multi-Token Prediction）、N-gram 匹配 | 接受率低时浪费算力；大 Batch 已进入算力受限区时反而产生负优化 |
| **M5** | **并行化拆维提带宽（Split-K / FlashDecoding）** | Decode 阶段 Batch 和 Head 数太少喂不满全部 SM 时，沿序列长度 `seq_len` 或 `K` 维切分并行读取，最后做轻量归约 | FlashDecoding、Split-K GEMM、PagedAttention V2 | 短序列下二次 Reduction 开销大过并行收益 |

---

## B. 击穿算力墙（Compute-bound）

| 编号 | 元模式名称 | 一句话物理原理 | 代表技术 / 实践 | 常见退化边界与代价 |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **低精度高密度计算（Low-Precision Tensor Core）** | 切换到硬件翻倍吞吐的指令路径（BF16 → FP8 → FP4），直接抬高算力天花板 | FP8 GEMM (Per-tensor / Block-wise / Per-token)、FP8 FlashAttention-3、NVFP4 | 量化 Scale 计算与转置开销；小矩阵下动态量化 overhead 占比高 |
| **C2** | **片上分块与流水线（Tiling & Warp Specialization）** | 精心选择 Tile 尺寸并分离 Producer（TMA 异步搬运）与 Consumer（MMA 计算）Warp，隐藏 SRAM 加载延迟 | FlashAttention-3、CUTLASS Ping-Pong / Persistent Kernel、Triton Autotune | 极度依赖硬件微架构与输入 Shape；Wave Quantization 导致特定 Shape 掉性能 |
| **C3** | **动态计算削减（Conditional / Sparse Compute）** | 按内容跳过冗余计算（如 MoE 稀疏激活、动态 Early Exit、块稀疏 Attention） | MoE Fused Kernel、DeepSeek NSA / Block-Sparse Attention | 路由负载不均导致木桶效应；非结构化稀疏难以利用 Tensor Core |
| **C4** | **前缀计算复用（Prefix Computation Reuse）** | 相同系统提示词/多轮历史不再重复 Prefill，直接命中已有 KV 状态 | RadixAttention、Automatic Prefix Caching (APC) | 缓存命中率低时引入索引维护和额外内存管理开销 |

---

## C. 击穿显存容量墙（Capacity-bound）

| 编号 | 元模式名称 | 一句话物理原理 | 代表技术 / 实践 | 常见退化边界与代价 |
| :--- | :--- | :--- | :--- | :--- |
| **V1** | **虚拟分页消除碎片（Paged Memory Management）** | 将连续 KV 拆为固定大小物理 Block 按需分配，消除预留导致的显存浪费 | PagedAttention、Block Table | 引入间接寻址开销，对 Kernel 访存合并提出更高要求 |
| **V2** | **分层存储卸载（Tiered KV Offloading）** | 将冷 KV 异步换出到 Host DRAM / NVMe 或远端 KV 池，腾出 HBM 给活跃请求 | LMCache、Mooncake、CPU/SSD KV Cache Offload | 受限于 PCIe / RDMA 带宽；换入时机未做好预取会直接阻塞首字延迟 |
| **V3** | **以算换存 / 峰值削峰（Chunking & Recomputation）** | 把大块中间激活分片执行，削平瞬时显存尖峰（如 Logits / 长 Prefill） | Chunked Prefill、Chunked LM Head、Activation Checkpointing | 过小 Chunk 会拉低计算密度并增加 Kernel 启动次数 |

---

## D. 击穿气泡与开销墙（Overhead & Comm-bound）

| 编号 | 元模式名称 | 一句话物理原理 | 代表技术 / 实践 | 常见退化边界与代价 |
| :--- | :--- | :--- | :--- | :--- |
| **O1** | **计算图固化消发射（CUDA Graph / Compilation）** | 把成百上千次碎 Kernel Launch 录制为单次 GPU 侧重放，消除 Python/CPU 发射气泡 | CUDA Graph、Piecewise CUDA Graph、`torch.compile` | 需要固定地址与静态 Shape（需 Padding 桶化）；录图增加启动耗时与常驻显存 |
| **O2** | **CPU-GPU 异步去同步（Zero-Overhead Async Scheduling）** | 让 CPU 提前调度下一步元数据、消除每步的同步等待（如 `.item()` / 同步采样），使 GPU 永不空等 | Async Output Processing、Overlap Scheduler（SGLang/vLLM V1） | 调试堆栈变异步更难排查；停止条件（EOS）可能多算 1 步需丢弃 |
| **O3** | **计算-通信重叠（Compute-Comm Overlap）** | 将 TP/EP 通信拆分为微批次（Micro-batch）或融合进 Kernel，与计算流并行执行以隐藏互联延迟 | Two-Batch Overlap (TBO)、DeepEP Async Dispatch/Combine、Fused GEMM+AllReduce | 小 Batch 切分后单个微批次算力密度下降；引入额外显存缓冲与同步复杂度 |
| **O4** | **工作负载解耦与隔离（Disaggregation & Scheduling）** | 物理或时间片隔离算力密集的 Prefill 与带宽/延迟敏感的 Decode，消除相互抢占抖动 | Prefill-Decode (PD) Disaggregation、Chunked Prefill | PD 分离需要高速 KV 传输网络，且 P/D 实例配比随流量分布变化需动态调节 |
