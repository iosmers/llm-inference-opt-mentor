# Profiler 观测与微消融验证指南

大模型推理优化严禁“只看一个平均总耗时就宣布成功”。本清单用于指导 AI 在 **Gate 3** 为人类提供**肉眼可见、可证伪的物理证据**。

---

## 一、精度门禁（先证“没算错”，再谈“变快了”）

| 优化类型 | 最低验收标准 | 常见作弊/隐蔽 Bug |
| :--- | :--- | :--- |
| **数学等价优化**（算子融合、CUDA Graph、异步调度、Split-K） | 对比 Baseline 输出：FP16/BF16 下 `allclose(rtol=1e-2, atol=1e-2)`，且 Cosine Similarity > `0.9999`；贪婪解码（temperature=0）生成文本完全一致（或仅在极少数概率接近处分叉） | 忘记清零输出缓冲、Mask 越界读脏数据、FP32 累加被误改为 FP16 累加导致精度崩塌 |
| **有损压缩优化**（量化、KV 稀疏、近似 Attention） | 输出 Logits 的 KL 散度 / Top-1 一致率 + 下游 PPL 或基准评测集抽样对比 | 只在随机正态分布张量上测误差（真实激活有 Outlier，必须用真实分布或校准集测试） |

---

## 二、物理指标对照表（用工具验证假设）

根据优化类型，优先选取最能“一眼看穿原理”的观测视图：

### 1. 气泡 / 调度 / 通信类优化 → 看 Timeline（`nsys` / PyTorch Profiler）
```bash
# 典型 nsys 抓取命令（仅抓稳态迭代，避免抓取初始化与 warmup）
nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi -o trace_after <your_cmd>
```
**核对清单**：
- CPU 侧 Python 调度线程是否跑在 GPU 执行前面（无明显 GPU 空白 Gap）？
- 同步调用（`cudaStreamSynchronize` / `cudaMemcpyDtoH`）是否减少或移出热路径？
- NCCL 通信 Kernel 与计算 Kernel 在不同 Stream 上是否真正重叠（而非串行排队）？

### 2. Kernel / 访存 / 算力类优化 → 看算子剖析（`ncu` / Triton Benchmark）
```bash
# 针对单个热点 Kernel 抓取 Roofline 与存储指标
ncu --set full --kernel-name <kernel_regex> --launch-skip 5 --launch-count 3 \
  -o ncu_report <your_cmd>
```
**必看 5 个硬核指标**：
1. `Compute (SM) Throughput (%)` vs `Memory Throughput (%)`：判断算子在 Roofline 的哪一侧。
2. `DRAM Bytes Read / Write`：直接验证算子融合或量化是否真的砍掉了 HBM 流量。
3. `Achieved Occupancy` & `Registers Per Thread`：检查融合后是否因寄存器超标触发 `Local Memory`（Spilling）导致性能不升反降。
4. `Warp Stall Reasons`（如 `Long Scoreboard` 等显存、`Barrier` 等同步）：定位算子内部真正的卡点。
5. `L1/TEX & L2 Cache Hit Rate`：验证 Tiling 或访存局部性是否生效。

### 3. 端到端服务类优化 → 严禁只报总吞吐
必须同时拆分以下维度：
- **延迟拆解**：TTFT（首字延迟，反映 Prefill） vs TPOT / ITL（每字延迟，反映 Decode），且同时看 **P50 与 P99**。
- **吞吐指标**：Output Tokens/s、Total Tokens/s（标明并发数与输入/输出长度分布）。
- **显存水位**：Peak Allocated VRAM、最大可支撑并发数。

---

## 三、30 行“微消融热力图”规范（人类理解利器）

每完成一个 L3 级 Kernel 或局部机制优化，推荐产出一个脱离大框架的独立微基准脚本（保存在 `playbook/experiments/`），扫描至少 2 个敏感维度（如 `batch_size × seq_len`），并直接输出可读的加速比矩阵：

```text
Speedup (Baseline / Optimized) — Fused RMSNorm+RoPE (H100, hidden=4096)
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│ bs \ seq │   128    │   1024   │   4096   │  16384   │
├──────────┼──────────┼──────────┼──────────┼──────────┤
│    1     │  1.72x   │  1.68x   │  1.45x   │  1.18x   │
│    8     │  1.54x   │  1.31x   │  1.12x   │  1.03x   │
│   64     │  1.15x   │  1.04x   │  0.98x   │  0.95x   │
└──────────┴──────────┴──────────┴──────────┴──────────┘
```

**解读要求**：AI 必须用 2 句话解释表格中的**拐点原因**（例如：“当 `bs × seq` 增大后，中间张量超出 L2 Cache 或算子不再受 Launch/轻量读写主导，融合后因寄存器压力上升导致高并发下略微倒退到 0.95x”）。

---

## 四、基准测试防踩坑自检

- [ ] 是否包含充分 Warmup（至少 5–10 次，排除 JIT/CUDA Graph 录制/cuBLAS 算法搜索耗时）？
- [ ] 是否使用 `torch.cuda.Event(enable_timing=True)` 或 `triton.testing.do_bench`（已处理 L2 Cache Flush 与 GPU 异步同步），而非直接用 `time.time()`？
- [ ] Decode 测速前是否清除了 L2 Cache（防止小张量反复命中 L2 给出虚高的 HBM 带宽假象）？
- [ ] 是否固定了相同输入分布与随机种子？
