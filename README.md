# LLM Inference Optimization Mentor (`llm-inference-opt-mentor`)

> **让 AI 加速大模型推理优化的同时，让你不再沦为“看不懂黑盒代码”的瓶颈。**

这是一个面向**大模型推理系统工程师**（vLLM / SGLang / TensorRT-LLM / CUDA / Triton）的 **AI Agent Skill + 个人推理优化知识复利库**。

它把 AI 从“直接甩出 300 行难懂 Diff 的代写机器”，改造为严格遵守**第一性原理理解门禁（Comprehension Gate）**的协作者：每次优化都必须讲清**物理墙定位 → 无代码机制 → 极简骨架 → Profiler/微消融实测 → 核心 10 行锚点 → 反事实自检**，并一键沉淀为可检索、可周度归并的单页原理卡片。

---

## 核心工作流

```mermaid
flowchart LR
    U["用户提出推理优化 / 贴入难懂 Diff"] --> M{"选择模式"}
    M -->|Mode A: 实施新优化| G0["Gate 0: L1/L2/L3 价值分级"]
    G0 --> G1["Gate 1: 12行假设 RFC<br/>(物理坐标 + 预期指标)"]
    G1 -->|人类确认| G2["Gate 2: ≤25行 Toy Model<br/>+ 原子化实现"]
    G2 --> G3["Gate 3: 精度门禁<br/>+ Profiler/微消融热力图"]
    G3 --> G4["Gate 4: 核心5~10行锚点<br/>+ 退化边界 + 反向费曼自检"]

    M -->|Mode B: 事后黑盒拆解| B1["一句物理定位 → 噪声剥离<br/>→ Toy Model 还原 → 反事实三问"]
    G4 --> C["Mode C: 自动落盘单页原理卡片<br/>playbook/cards/ + INDEX.md"]
    B1 --> C
    C --> D["Mode D: 周度聚类归并<br/>沉淀至 16 个底层元模式"]
```

---

## 仓库目录结构

```text
.
├── README.md                                                     # 本说明文档
├── LICENSE                                                       # MIT 协议
├── .gitignore                                                    # 已屏蔽 nsys/ncu 大体积 trace 与缓存
├── .agents/
│   └── skills/
│       └── llm-inference-opt-mentor/                             # 标准 Agent Skill（自包含，可复制到任意项目）
│           ├── SKILL.md                                          # 主指令：4 种协作模式 + Gate 0~4 门禁协议
│           ├── references/                                       # 渐进式按需加载的深度参考手册
│           │   ├── bottleneck-taxonomy.md                        # 4 大物理墙 × 5 层架构坐标图与 Roofline 速算
│           │   ├── meta-patterns-catalog.md                      # 大模型推理 16 个核心优化元模式速查表
│           │   └── profiling-checklist.md                        # nsys / ncu / 精度验证 / 微消融热力图指南
│           ├── resources/                                        # 标准化输出模板
│           │   ├── rfc-template.md                               # 优化前 12 行假设 RFC 模板
│           │   ├── opt-card-template.md                          # 单页优化原理卡片模板
│           │   └── weekly-digest-template.md                     # 周度模式归并复盘模板
│           ├── examples/
│           │   └── example-card-fused-add-rmsnorm.md             # 高质量范例：Decode 阶段 Residual+RMSNorm 融合
│           └── scripts/
│               └── init_opt_card.py                              # 零依赖 CLI：自动编号建卡、刷新索引、生成周报
└── playbook/                                                     # 你的个人推理优化知识复利库
    ├── INDEX.md                                                  # 全量卡片总索引与物理墙分布统计（脚本自动维护）
    ├── cards/                                                    # 单页优化原理卡片沉淀目录
    ├── weekly/                                                   # 每周模式归并复盘目录
    └── experiments/
        └── micro_ablation_template.py                            # 独立的 CUDA 微消融热力图基准脚本模板
```

---

## 快速安装与跨项目启用

本 Skill 采用标准开放目录规范（`SKILL.md` + 相对路径资源），不绑定本机绝对路径，可在所有主流 AI 编程助手中直接启用：

### 方式 1：在 Antigravity / Gemini 中全局启用（推荐）
将 Skill 目录软链接或复制到全局配置目录，以后你在任何推理仓库（如 `vllm/`、`sglang/`、`TensorRT-LLM/`）都能自动触发：

```bash
mkdir -p ~/.gemini/config/skills
cp -r .agents/skills/llm-inference-opt-mentor ~/.gemini/config/skills/
```
*(也可以用 `ln -s "$(pwd)/.agents/skills/llm-inference-opt-mentor" ~/.gemini/config/skills/llm-inference-opt-mentor`，修改本仓库即可全局同步。)*

### 方式 2：单项目内启用
直接将 `.agents/skills/llm-inference-opt-mentor` 复制到任意目标项目的 `.agents/skills/` 目录下即可。

### 方式 3：在其他 AI Agent 中复用
- **Claude Code**：复制到 `~/.claude/skills/llm-inference-opt-mentor/`（或项目 `.claude/skills/`）
- **Codex / 其他兼容 `SKILL.md` 的 Agent**：直接挂载 `.agents/skills/llm-inference-opt-mentor/`

---

## 日常使用话术示例

触发本 Skill 后，你只需像平时一样对话：

- **Mode A（优化前全流程陪跑）**
  > “使用 `llm-inference-opt-mentor` skill，帮我优化这段 Decode Attention 的 KV Cache 读取延迟，先按 Gate 1 给我假设 RFC。”
- **Mode B（事后拆解 AI 或开源 PR 的黑盒改动）**
  > “用 `llm-inference-opt-mentor` 帮我拆解下面这个 vLLM PR / AI 刚生成的 Diff，别逐行翻译代码，按物理瓶颈和核心 10 行给我讲透。”
- **Mode C（把刚搞懂的优化落盘成卡片）**
  > “把刚才这个优化按 `llm-inference-opt-mentor` 的 Mode C 沉淀成一张原理卡片。”
- **Mode D（每周五 20 分钟复盘归并）**
  > “按 Mode D 帮我总结最近 7 天的优化卡片，看看我反复用了哪些元模式、还有哪些物理墙盲区。”

---

## 卡片管理脚本 CLI 用法

所有功能基于 Python 3 标准库，无需安装任何第三方依赖：

```bash
SCRIPT=".agents/skills/llm-inference-opt-mentor/scripts/init_opt_card.py"

# 1. 新建一张编号卡片并自动更新 playbook/INDEX.md
python3 "$SCRIPT" create \
  --title "Decode 阶段 Fused RoPE + KV Cache 写入" \
  --slug "fused-rope-kv-write" \
  --wall memory_bw \
  --layer kernel \
  --level L3 \
  --pattern "M1 算子融合"

# 2. 查看最近 7 天的卡片与物理墙分布
python3 "$SCRIPT" list --days 7

# 3. 生成本周模式归并草稿（自动汇总本周卡片与物理墙计数）
python3 "$SCRIPT" weekly

# 4. 手动修改卡片元数据后，一键重建总索引
python3 "$SCRIPT" reindex
```

> 提示：若在别的推理仓库中运行本脚本，可通过 `--playbook-dir /path/to/your/repo/playbook` 把卡片统一归档回你的个人知识库仓库。
