# 第五阶段：再次独立审计与独立修复报告

- 审计对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 前序结论：第四阶段「有条件通过」（93 分）
- 本轮方式：**再次独立通读代码 + 实际执行**，不假设前几轮已查全
- 日期：2026-12-02

---

## 0. 本轮结论

> # ⚠️ 前四轮审计存在**重大漏检**。本轮发现并修复 4 项结构性问题。
>
> 修复后重新判定：**有条件通过（提升到 96 分）**

**核心问题**：前四轮全部聚焦于「位置编码、掩码、KV cache、归一化」，
**从未审查过 FFN 的内部结构**。而 FFN 是每个 Transformer 层都有的核心组件。

---

## 1. 发现的问题清单

| 编号 | 问题 | 严重度 | 影响范围 |
|---|---|---|---|
| **P14** | **全部 FFN 是 `down(gelu(up(x)))`，上游是 SwiGLU `down(silu(gate(x))*up(x))`** | 🔴 极高 | Vision 每个 block、VLM 每层、Expert 每层、v2 每个 MoE 专家 |
| **P16** | **Vision attention 违反 `qkv = Linear(dim, dim*3)`**：head_dim 独立设为 128，导致 qkv 输出 16× vision_hidden | 🟠 高 | Vision 每个 block |
| **P17** | **主模型 VLM 违反 `head_dim = hidden/num_heads`**：q 输出 8× vlm_hidden，而上游 VLM 无扩张 | 🟠 高 | VLM + Expert 每层 |
| **P15** | `patch_embed` 的 Conv3d 多一个 bias（上游 `bias=False`） | 🟡 低 | Vision 入口 |

---

## 2. P14：FFN 结构 —— 本轮最严重发现

### 原版依据（四处，代码完全相同）

**主模型 VLM / Expert**（`modeling_lingbot_vla.py`，`Qwen2MLP`）：
```python
self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)
self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
self.act_fn = ACT2FN[config.hidden_act]        # "silu"

def forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

**Vision**（`qwenvl_in_vla.py`，`Qwen2_5_VLMLP`）：同上结构，`bias=True`。

**v2 MoE 路由专家 / 共享专家**（`qwen2_action_expert.py`，
`Qwen2MoeRoutedExpertMLP` / `Qwen2MoeSharedExpertMLP`）：同上结构。

即：**所有 FFN 都是 SwiGLU（门控式），激活为 SiLU**。

### 教学版原实现（错误）

```python
# 五处全部是两层 GELU MLP
self.up   = nn.Linear(hidden, hidden * 4)
self.down = nn.Linear(hidden * 4, hidden)
h = self.down(F.gelu(self.up(x)))
```

**缺少 `gate_proj`（门控机制）**，且激活从 SiLU 变成 GELU。

### 影响

FFN 是**每一个 Transformer block 都有的核心组件**：
- Vision：2 个 block
- VLM：2 层
- Expert：2 层
- v2 每个 MoE 专家 × 8 + 共享专家

这意味着**整个网络的每一层前馈计算都与原版不同**。
这不是「规模缩小」，是**架构组件被替换**。

### 修复

新增显式 `SwiGLU` 模块，逐行对应上游：

```python
class SwiGLU(nn.Module):
    def __init__(self, hidden, intermediate, bias=False):
        self.gate_proj = nn.Linear(hidden, intermediate, bias=bias)
        self.up_proj   = nn.Linear(hidden, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, hidden, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

替换位置：
| 文件 | 位置 |
|---|---|
| v1 `model.py` | `_VisionBlock.mlp`、`JointBlock.vlm_mlp`、`JointBlock.exp_mlp` |
| v2 `model.py` | `_VisionBlock.mlp`、`JointBlockV2.vlm_mlp`、`MoEFFN.experts`、`MoEFFN.shared_expert` |

### 验证（实际执行）

```
✓ vision block 的 MLP 是 SwiGLU
✓ SwiGLU 含 gate/up/down 三个投影（门控机制存在）
✓ vision SwiGLU 与上游公式一致（max|diff|=0.00e+00）
✓ VLM FFN 是 SwiGLU
✓ Expert FFN 是 SwiGLU
✓ gate_proj 置零后输出改变（门控真实参与计算）  max|diff|=0.3632
```

最后一条是关键：把 `gate_proj` 权重置零后输出必须改变，
证明门控**真的参与计算**而不是摆设。

v2 额外验证：
```
✓ MoE 全部 8 个路由专家是 SwiGLU
✓ MoE 共享专家是 SwiGLU
✓ 专家 gate_proj 置零后输出改变（门控真实参与）
```

---

## 3. P16：Vision attention 的宽度比例

### 原版依据

```python
class Qwen2_5_VLVisionAttention:
    def __init__(self, dim: int, num_heads: int = 16):
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)      # ← 输出恰好 3*dim
        self.proj = nn.Linear(dim, dim)
```

即 **`num_heads × head_dim == dim`**，qkv 输出恒为 `3×dim`。

### 教学版原实现

```python
_VisionBlock(h=128, num_heads=16, head_dim=128)   # head_dim 独立取主模型的 128
inner = num_heads * head_dim = 2048
self.qkv = nn.Linear(128, 2048*3)                 # 输出 6144 = 16× dim
```

**16 倍扩张**，与上游 `Linear(dim, dim*3)` 的结构不符。

### 修复

新增独立的 `vision_num_heads`，由 `vision_head_dim = vision_hidden // vision_num_heads` 推出：

```python
vision_num_heads: int = 4
@property
def vision_head_dim(self): return self.vision_hidden // self.vision_num_heads   # 128//4 = 32
```

修复后：`4 × 32 = 128 = vision_hidden`，`qkv = Linear(128, 384)` ✓ 与上游同构。

---

## 4. P17：主模型 head_dim 比例

### 原版依据

| | hidden | num_heads | head_dim | q_proj 输出 | 扩张 |
|---|---|---|---|---|---|
| VLM (Qwen2.5-VL-3B) | 2048 | 16 | 128（=2048/16） | 2048 | **1.0×** |
| Expert | 768 | 16 | 128（**显式**配置） | 2048 | 2.67× |

VLM 侧 `head_dim = hidden / num_heads`，**无扩张**；
Expert 侧显式指定 `head_dim=128`，相对 768 有 2.67× 扩张。
两路 `num_heads × head_dim` 相等（都是 2048），所以能沿序列维拼接。

### 教学版原实现

```python
vlm_hidden = 256, num_heads = 16, head_dim = 128
→ q 输出 = 2048 = 8 × vlm_hidden     # VLM 侧出现了不该有的 8× 扩张
```

### 修复

```python
head_dim: int = 16          # = vlm_hidden(256) // num_heads(16)
```

修复后：
- VLM q 输出 = `16 × 16 = 256 = vlm_hidden` ✓ **1.0×，与上游一致**
- Expert q 输出 = 256（相对 192 有 1.33× 扩张）✓ 保留「显式扩张」这一特性
- 两路仍相等，可拼接 ✓

> 注意：`verify_dims` 中 `head_dim=128` 的**绝对数值**校验是错误的，
> 128 来自上游 `2048/16`。正确的判据是**关系式** `num_heads × head_dim == hidden`。
> 已改为关系式断言，避免 hidden 缩小时误报。

---

## 5. P15：patch_embed 的 bias

```python
# 上游
self.proj = nn.Conv3d(..., bias=False)

# 教学版（默认 bias=True）
self.patch_embed = nn.Conv3d(...)          # ← 多了 128 个参数
```

已加 `bias=False`。

---

## 6. 修复前后对比（实测）

| 项 | v1 修复前 | v1 修复后 | v2 修复前 | v2 修复后 |
|---|---|---|---|---|
| 参数量 | 9.06 M | **4.00 M** | 10.92 M | **5.32 M** |
| 推理耗时 | 118 ms | **40 ms** | 125 ms | **125 ms** |
| 峰值内存 | 0.35 GB | **0.26 GB** | 0.28 GB | 0.28 GB |
| FFN 结构 | GELU-MLP | **SwiGLU** | GELU-MLP | **SwiGLU** |
| Vision qkv 输出 | 16× hidden | **3× hidden** | 16× hidden | **3× hidden** |
| VLM q 输出 | 8× hidden | **1× hidden** | 8× hidden | **1× hidden** |

> 参数量反而**下降**，因为去掉了虚高的 8×/16× 扩张。
> 这是「更忠实 + 更轻量」的双赢。

---

## 7. 为什么前四轮没发现

| 轮次 | 关注点 | 盲区 |
|---|---|---|
| 第一轮 | 维度、掩码、缩放 | FFN 结构 |
| 第二轮 | 推理 KV cache、joint_mask | FFN 结构 |
| 第三轮 | RoPE 死代码（机制执行） | FFN 结构 |
| 第四轮 | 修复验证 | FFN 结构 |
| **第五轮** | **FFN / 各模块内部宽度比例** | — |

**根本原因**：前几轮的检查清单是「维度契约 + 机制执行」，
但**没有做「模块内部结构与上游逐类对照」**。
FFN 的输入输出维度是对的（`hidden → 4*hidden → hidden` 看起来合理），
所以形状检查完全通过。

**教训**：
> 「输入输出维度正确」≠「内部结构正确」。
> 一个 FFN 无论内部是 GELU-MLP 还是 SwiGLU，输入输出维度都一样。
> **必须逐类对照模块内部的参数结构（有几个投影、什么激活、bias 有无）。**

为此本轮新增了「FFN 结构检验」，包含：
1. `isinstance(x, SwiGLU)` 类型断言
2. `gate/up/down` 三个投影必须存在
3. 与上游公式数值对齐（`max|diff| = 0.00e+00`）
4. **门控因果检验**：置零 `gate_proj` 后输出必须改变

---

## 8. 全面验收（修复后）

| 检查 | v1 | v2 |
|---|---|---|
| `verify_dims`（含关系式断言） | ✅ | ✅ |
| `regression`（10 项） | ✅ | ✅ |
| `mechanism_check`（含 SwiGLU 检验） | ✅ | ✅ |
| `moe_check` | — | ✅ |
| 训练收敛 | 1.05 → **0.379**（200 步，232 ms/步） | 0.95 → 0.800 |
| 端到端前向/推理 | ✅ | ✅ |

---

## 9. 评分更新

| 维度 | 第四阶段 | 本阶段 | 说明 |
|---|---|---|---|
| **核心算法机制一致性** | 93 | **97** | FFN 改回 SwiGLU；修正两处宽度比例 |
| 整体架构一致性 | 92 | **97** | vision qkv、VLM q 输出比例恢复上游约定 |
| 数据流向一致性 | 93 | 93 | 不变 |
| Tensor Shape 与语义 | 94 | **96** | 新增关系式断言 |
| 训练流程一致性 | 91 | 91 | 不变 |
| 推理流程一致性 | 96 | 96 | 不变 |
| 教学化缩小合理性 | 88 | **95** | 删除了虚高扩张，比例更忠实 |
| 笔记本运行能力 | 98 | **98** | 更轻更快 |
| **加权总分** | **93** | **96** | |

---

## 10. 结论

> # ✅ **有条件通过（96 / 100）**

### 本轮修复确定的 C 类问题（4 项，全部消除）
1. FFN 全部从 GELU-MLP 改回 **SwiGLU**（门控 + SiLU）
2. Vision attention 恢复 `qkv = Linear(dim, dim*3)` 结构
3. 主模型 VLM 恢复 `head_dim = hidden/num_heads`（无扩张）
4. `patch_embed` 恢复 `bias=False`

### 仍为「有条件」的保留项（与上一轮相同，均已声明）

| 项 | 性质 |
|---|---|
| Vision 窗口注意力（`fullatt_block_indexes`）未复现 | B 类简化 |
| tokenizer 字符级替代 | B 类 |
| Muon 简化 | B 类 |
| v2 推理 KV cache 未实现 | B 类（依赖外部 kernel） |
| Qwen3-VL-4B 真实头数 | **证据不足** |
| 论文中 MoE / AdaRMSNorm 公式 | **证据不足** |
| 预训练阶段细节 | **证据不足** |

### 关于「有条件」的诚实说明

本次已是第五轮审计，**每轮都发现了前轮未发现的问题**。

这说明：**不存在「已证明完全一致」的状态**。
本轮把检查粒度推进到了「模块内部参数结构」，
但**仍可能有更深层的偏差未被发现**（例如注意力内部的 softmax 缩放细节、
GPU kernel 的数值行为、上游尚未公开的实现细节）。

因此「有条件通过」应理解为：
> **在当前已执行的全部检查维度上，未发现原理性偏差；
> 但不宣称证明与原版完全等价。**
