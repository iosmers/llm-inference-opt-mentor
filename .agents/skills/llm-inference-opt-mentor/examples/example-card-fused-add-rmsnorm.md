---
id: "OPT-000"
date: "2026-12-01"
title: "Decode 阶段 Residual Add + RMSNorm 算子融合（示例卡片）"
level: "L3"
layer: "kernel"
wall: "memory_bw"
pattern: "M1 算子融合 (Kernel Fusion)"
hardware: "NVIDIA H100 SXM (80GB)"
framework: "Triton / Custom PyTorch Op"
status: "example"
---

# OPT-000：Decode 阶段 Residual Add + RMSNorm 算子融合（示例卡片）

> **一句话定位**：在 `kernel` 层攻克 `memory_bw`（显存带宽）墙，运用 **M1 算子融合**，把残差相加的中间结果留在寄存器中直接算 RMSNorm，单层省掉 1 次完整隐状态的 HBM 读写往返与 1 次 Kernel Launch，代价是单个 Block 的寄存器占用上升、极端大 `hidden_size` 下需注意 Occupancy。

---

## 1. 瓶颈现象与物理归因

- **触发场景**：Llama-3-8B/70B 风格 Transformer 的 Decode 阶段（每层执行 2 次 `Residual Add + RMSNorm`，80 层共 160 次），`batch_size ∈ [1, 64]`，`hidden_size = 4096 / 8192`。
- **瓶颈证据**：
  - 两个算子均是逐元素/行归约操作，算术强度（AI）< `1 FLOP/Byte`，远低于 H100 BF16 拐点（~295），属于**纯显存带宽 + 小 Kernel Launch 受限**。
  - `ncu` 显示未融合前 `add` 与 `rms_norm` 各自执行一次完整 HBM 读写，中间张量 `hidden_states` 刚写回 HBM 下一微秒又被读出。

## 2. 核心原理（改前 vs 改后）

```text
[改前：2 次 Kernel Launch，总计 5 次隐状态级 HBM 访问]
  HBM ──(读 x, residual)──▶ [Kernel 1: Add] ──(写 res_out)──▶ HBM
                                                               │
  HBM ◀──(写 norm_out)─── [Kernel 2: RMSNorm] ◀──(重读 res_out, 读 weight)──┘

[改后：1 次 Kernel Launch，总计 4 次隐状态级 HBM 访问，省去中间重读]
  HBM ──(读 x, residual, weight)──▶ [Fused Kernel: 寄存器内 Add → 原地写新 residual + 直接算 RMSNorm] ──▶ HBM (norm_out, new_residual)
```

- **物理量估算**（令单份隐状态张量大小为 $S = B \times H \times 2\text{B}$）：
  - 改前流量：Add（读 $2S$ + 写 $1S$）+ RMSNorm（读 $1S$ + 写 $1S$，忽略小权重）= **$5S$**，2 次 Launch。
  - 改后流量：读 $2S$（`x`, `residual`）+ 写 $2S$（更新后的 `residual`, `norm_out`）= **$4S$**，1 次 Launch。
  - 理论带宽流量下降 **20%**；在极小 Batch（Launch 延迟主导）下，省去 1 次 Kernel Launch 可带来额外 **30%~50%** 收益。

## 3. 核心代码锚点（只保留真正生效的 12 行）

- **代码位置**：`kernels/fused_add_rmsnorm.py`（其余 Wrapper、Autograd、Shape 校验约 120 行均为胶水代码，可跳过）

```python
# 一个 Triton Program 处理一行 (1 个 Token 的完整 hidden_size)
x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
r = tl.load(res_ptr + cols, mask=mask, other=0.0).to(tl.float32)

# 核心生效点：相加结果留在寄存器，不重新从 HBM 读回，直接参与方差归约
h = x + r
tl.store(res_ptr + cols, h.to(tl.bfloat16), mask=mask)      # 写回更新后的残差供下一层用

var = tl.sum(h * h, axis=0) / hidden_size
rstd = tl.rsqrt(var + eps)
w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
tl.store(out_ptr + cols, (h * rstd * w).to(tl.bfloat16), mask=mask)
```

## 4. 实测验证与失效边界

- **精度验证**：与 PyTorch FP32 累加参考实现对比，BF16 下 `max_abs_diff = 3.9e-3`，`cosine_sim = 0.999998`。
- **物理指标核对**：`ncu` 实测单层 DRAM 总流量下降 **19.6%**（与理论 20% 吻合），Kernel 数量减半。
- **Shape 敏感性 / 微消融**（`hidden_size = 8192`，BF16，示例参考数据）：

| `batch_size` (Decode Token 数) | Baseline (2 Kernels) | Fused (1 Kernel) | Speedup | 结论 |
| :---: | :---: | :---: | :---: | :--- |
| `1` | 14.2 μs | 7.9 μs | **1.80x** | Launch 开销减半 + 带宽节省双叠加 |
| `32` | 21.8 μs | 15.6 μs | **1.40x** | 带宽节省 + 减少 L2 抖动 |
| `256` | 94.5 μs | 78.1 μs | **1.21x** | 贴近理论 5S→4S 带宽极限（1.25x） |
| `2048`（Prefill 级大 Token） | 712 μs | 598 μs | **1.19x** | 稳定维持纯带宽压缩收益 |

- **何时关闭 / 回退**：
  1. 当 `hidden_size` 超大（如 > 32768）导致单个 Block 无法把整行放进寄存器/SRAM 时，单 Pass 融合会触发 **Register Spilling（溢出到本地内存）**，必须改回两趟扫描（Two-Pass）或回退。
  2. 如果上层已经被 `torch.compile`（Inductor）自动融合为等价 Triton Kernel，手工维护自定义 Kernel 反而增加维护成本，应直接复用编译器产物。

## 5. 反事实自检

- **Q1（如果把 `h = x + r` 的 `.to(tl.float32)` 去掉，全程 BF16 计算会怎样？）**：
  - 带宽和速度几乎不变（计算不是瓶颈），但 `h * h` 累加在 8192 维上会迅速损失精度甚至溢出，导致生成乱码——典型“省了不该省的算力、毁了数值精度”。
- **Q2（为什么 Decode 整模型端到端提速远小于单算子的 1.8x？）**：
  - 按阿姆达尔定律（Amdahl's Law），RMSNorm 原本只占整层耗时 ~3%–6%（大头在 GEMM 和 KV Attention），但在小 Batch 极致低延迟场景 + 配合 CUDA Graph 时，每层省下的几微秒乘以 80 层仍可观。
- **关联卡片**：无（首张示例卡片；后续任何 `M1 算子融合` 如 Fused RoPE+KV Write、Fused SwiGLU 均可关联本卡）
