# 第三阶段：蚂蚁灵波 VLA 教学版 —— 独立复审与原理一致性验收报告

- 复审对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2），commit `38f8c1f`
- 对照基准：`vla/lingbot-vla`、`vla/lingbot-vla-v2`（上游官方代码）、
  `transformers` 库 `Qwen2VLImageProcessor`（权威第三方实现）
- 复审方式：**重新读取全部代码 + 实际执行验证**，不采信前两轮结论
- 复审日期：2026-12-02
- **注意：本报告的「不通过」结论已被第四阶段修复解决。**
  修复后复审见 [`AUDIT4_修复后独立复审报告.md`](AUDIT4_修复后独立复审报告.md)，
  结论为「有条件通过」。本文档保留作为问题发现过程的记录。

---

## 0. 最终验收结论

> # ❌ **不通过**

**理由**：发现一项**此前被错误宣称已修复、实际完全未生效**的原理性缺陷（P2 / 2D-RoPE），
并且发现回归测试体系**无法检出此类缺陷**。

| 判定项 | 结果 |
|---|---|
| 核心算法机制忠实于原版 | ❌ 2D-RoPE 完全未执行（死代码） |
| 只有合理的工程规模缩小 | ⚠️ 存在多余的原版没有的参数（vision pos_embed） |
| 声称已修复的问题是否真的修复 | ❌ P2 是虚假修复 |

**但需明确**：P1、P4、P5 经独立复核**确实已正确修复**（有执行证据）。
问题集中在 P2，且是「测试没覆盖 → 虚假通过」这一类最危险的情况。

---

## 1. 独立复核：前两轮结论的真伪

| 编号 | 上轮宣称 | 本轮独立复核 | 证据 |
|---|---|---|---|
| P1 缩放 | ✅ 已修 | **✅ 属实** | `max\|vision − prefix[:192]\| = 0.0` |
| P2 2D-RoPE | ✅ 已修 | **❌ 虚假修复** | `self.rotary_emb(...)` 调用次数 = **0** |
| P3 头数约束 | ✅ 已修 | ✅ 属实 | 断言拦截 + 前向通过 |
| P4 KV cache | ✅ 已修 | **✅ 属实** | 相对误差 `1.82e-07`，cache K `(1,264,2,128)` |
| P5 3D mask | ✅ 已修 | ✅ 属实 | 形状 `(B,50,55)`，差异 `0.00e+00` |

---

## 2. 核心问题清单（按严重度）

### 🔴 P2-b：2D-RoPE 是死代码，从未执行（**严重，推翻上轮结论**）

**位置**：`learn_lingbot_vla/tinyvla/model.py`

| 行号 | 内容 | 状态 |
|---|---|---|
| 167 | `self.rotary_emb = VisionRotaryEmbedding(h // cfg.num_heads // 2)` | 定义 |
| 228-262 | `class VisionRotaryEmbedding` | 定义 |
| 284-285 | `q = _apply_rope_vision(q, cos, sin)` | 条件分支内 |
| **`VisionEncoder.forward`** | **只有 `x = blk(x)`，未计算 cos/sin，未传参** | **未调用** |

**执行证据**：
```bash
$ grep -c 'self.rotary_emb(' tinyvla/model.py
0                       # ← 从未调用
```

`VisionEncoder.forward` 的实际代码：
```python
for blk in self.blocks:
    x = blk(x)          # ← 没有传 cos/sin
```
因此 `_VisionBlock.forward` 里 `if cos is not None:` 永远为 False，
`_apply_rope_vision` **一次都没执行**。

**原版依据**（`qwenvl_in_vla.py:466-497`）：
```python
rotary_pos_emb = self.rot_pos_emb(grid_thw)        # 真的算了
emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
position_embeddings = (emb.cos(), emb.sin())       # 真的算了
for layer_num, blk in enumerate(self.blocks):
    hidden_states = blk(hidden_states, cu_seqlens=..., position_embeddings=position_embeddings)
```

**决定性实验**（把 `rotary_emb` 换成「一调用就抛异常」的桩）：

```python
class Boom(nn.Module):
    def forward(self, *a, **k):
        raise RuntimeError("ROPE_WAS_CALLED")

m.vision.rotary_emb = Boom()
m.vision(x)          # ← 仍然成功返回
# 输出: ✓ vision 前向成功 -> 即使 rotary_emb 抛异常也不影响
```

**若 RoPE 参与计算，这里必然抛异常。它没有抛 → 铁证：RoPE 从未执行。**

**次生问题**：即便把调用接上，当前实现也是错的：
- `VisionRotaryEmbedding(dim_half = h // num_heads // 2)` = `128//16//2 = 4`
- 上游是 `Qwen2_5_VisionRotaryEmbedding(head_dim // 2)` = `128//2 = 64`
- 实际验证会崩溃：`RuntimeError: The size of tensor a (64) must match the size of tensor b (8)`

**对原理一致性的影响**：**高**。
Vision Transformer 变成了**无任何位置信息**的纯 patch 集合置换等变网络。
图像空间结构完全丢失，与原版「2D 空间感知」的核心能力不符。

**必须修改**：
1. `VisionRotaryEmbedding` 的维度改为 `head_dim // 2`（=64）
2. `VisionEncoder.forward` 真正计算 cos/sin 并传入每个 block
3. 在 `regression.py` 增加「RoPE 非空且维度正确」的断言

---

### 🟠 P9：patch 序列顺序与真实 image processor 不一致（**新发现**）

**位置**：`learn_lingbot_vla/tinyvla/data.py::to_patch_sequence`

**权威依据**（`transformers` 库 `Qwen2VLImageProcessor._preprocess` 第 114-125 行）：
```python
patches = patches.reshape(grid_t, temporal_patch_size, channel,
                          grid_h // merge_size, merge_size, patch_size,
                          grid_w // merge_size, merge_size, patch_size)
patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
flatten_patches = patches.reshape(grid_t * grid_h * grid_w, ...)
```
实测该变换的输出顺序为 **2×2 分组连续**：
```
[0, 1, 16, 17, 2, 3, 18, 19, ...]     # 组0 = (0,0)(0,1)(1,0)(1,1)
```

**教学版实际输出**（实测）：
```
[0, 1, 2, 3, 4, 5, 6, 7, ...]         # 行优先
```

**影响分析**：
- ✅ 教学版**内部自洽**：`view(8,2,8,2).permute(0,1,3,2,4,5)` 得到的分组
  `[0,1,16,17]` 恰好对应空间 2×2 相邻 patch，语义正确
- ❌ 但**字节序与真实 image processor 不同** → 无法直接喂真实的
  `Qwen2_5_VLImageProcessor` 输出，换成真实数据时会出现静默的错误

**对原理一致性的影响**：**中**。不影响教学版自身计算正确性，
但破坏了「与上游数据管线可对接」这一契约。

**建议修改**：`to_patch_sequence` 改为 2×2 分组顺序；
同时 `VisionEncoder` 的 merge 改用上游的 `reshape(seq//4, 4, -1)` 直接取连续 4 个。

---

### 🟡 P10：Vision 多了一个原版没有的 `pos_embed`（新发现）

**位置**：`learn_lingbot_vla/tinyvla/model.py:168-169`
```python
self.pos_embed = nn.Parameter(torch.zeros(1, cfg.num_patches, h))
x = x + self.pos_embed
```

**原版依据**：`Qwen2_5_VisionTransformerPretrainedModel.__init__`（`qwenvl_in_vla.py:330-356`）
中**完全没有 `pos_embed`** —— 上游 Vision 的位置信息**全部来自 2D-RoPE**。

**影响**：**低-中**。多一个可学习参数，不改变拓扑，
但属于「增加了原版没有的机制」，且掩盖了 P2-b（因为有无 RoPE 前向都能跑）。

**建议**：删除 `pos_embed`，位置信息只由 2D-RoPE 提供（与上游一致）。

---

### 🟡 P11：回归测试无法检出 P2-b 这类缺陷（**体系性问题**）

**位置**：`learn_lingbot_vla/tinyvla/regression.py`

```bash
$ grep -n 'rotary\|rope\|cos\|2D' tinyvla/regression.py
（无输出）
```

回归脚本的「5) 数据流完整性」只检查 `vision` 的输出形状，
**不检查内部机制是否真的执行**。这导致 P2-b 这种「形状对、机制没跑」的缺陷
被判定为通过。

**影响**：**高**（它是其他缺陷得以漏检的原因）。

**必须修改**：增加「机制存在性」断言：
- `VisionEncoder.forward` 内 `self.rotary_emb` 被调用（可用计数器/或直接检查输出对位置敏感）
- 更本质的检验：**打乱 patch 顺序，输出必须改变**（若位置编码生效则必然改变）

---

### 🟢 P12：Vision 窗口注意力未复现（已知，B 类简化）

上游 `fullatt_block_indexes=[7,15,23,31]` + `window_size=112` 的
global-local 混合注意力未实现。已在前两轮声明，本轮确认**仍未实现**。

**影响**：**中**（属已声明的 B 类简化）。可保留，但需在结论中体现。

---

## 3. 逐模块架构对照表

| 模块 | 原版算法 | 教学版实际算法 | 一致 | 证据等级 |
|---|---|---|---|---|
| **Vision patch embed** | Conv3d(3→h, [2,14,14]) | 同 | ✅ | A |
| **Vision 位置编码** | **仅 2D-RoPE**（h/w 各半维） | **无**（pos_embed 是原版没有的，RoPE 死代码） | ❌ **P2-b** | A |
| Vision 注意力 | window + global 混合 | 全序列 | ⚠️ 简化 | A |
| Vision → token | spatial merge 2×2 → 64 | 同（但分组顺序不同，P9） | ⚠️ | A |
| **Language encoder** | Qwen2.5-VL BPE + embed_tokens | 字符 hash + nn.Embedding | ⚠️ 替代（P6） | A |
| **多模态融合** | 序列维拼接 + 共享注意力 | 同 | ✅ | A |
| **Attention Q/K/V** | 双流各自投影后 cat(dim=1) | 同 | ✅ | A |
| **Mask** | cumsum 规则 + prefix 全可见 | 同 | ✅ | A |
| **RoPE（主模型）** | max_wavelength=10000，两流共用 position_ids | 同 | ✅ | A |
| **Action expert** | Qwen2 层，768 宽，GQA 16/2 | 同（192 宽） | ✅ | A |
| **Action head** | `action_out_proj` → max_action_dim | 同 | ✅ | A |
| **Action chunking** | chunk=50，一次出 50 步 | 同 | ✅ | A |
| **Loss** | L1_fm + joint_mask 加权 | 同 | ✅ | A |
| **推理** | prefix 填 KV cache → 10 步 Euler | 同 | ✅ | A |
| **训练 pipeline** | 梯度裁剪 + clip + 日志 | 同（去并行） | ✅ | A |

---

## 4. 核心计算机制逐项审计

| 机制 | 原版 → 教学版 | 差异 | 影响原理 |
|---|---|---|---|
| 视觉特征提取 | Conv3d patchify → ViT → merge | merge 分组顺序不同 | 中（P9） |
| **视觉位置编码** | **2D-RoPE（h/w 分别编码）** | **无任何位置编码** | **高（P2-b）** |
| 语言编码 | BPE embed | 替代实现 | 低（已声明） |
| 多模态交互 | 序列拼接 + 联合注意力 | 一致 | — |
| Q/K/V 构造 | 各自投影 → cat(seq) | 一致 | — |
| Mask 参与 | `cumsum[j]<=cumsum[i]` + pad 与 | 一致 | — |
| Transformer 序列处理 | 36 层双流 | 2 层 | 低（A 类） |
| 动作特征生成 | state+noisy_action+time → MLP | 一致 | — |
| Loss | `L1(u_t, v_t)` 按 joint_mask 加权 | 一致 | — |
| 梯度传播 | 只经 expert 路径回传 | 一致（已核实） | — |
| 推理动作生成 | KV cache + 10 步 Euler | 一致 | — |

---

## 5. Tensor 流转表（实测）

| 环节 | 输入 Shape | 输出 Shape | dtype | 实测 |
|---|---|---|---|---|
| 原始图像 | (3, 224, 224) | — | float32 | — |
| patch 序列 | (3,224,224) | **(3, 256, 1176)** | f32 | ✅ |
| patch embed | (3,256,1176) | (3,256,128) | f32 | ✅ |
| ViT blocks | (3,256,128) | (3,256,128) | f32 | ✅ |
| spatial merge | (3,256,128) | **(3, 64, 256)** | f32 | ✅ |
| 语言编码 | (1,72) int64 | (1,72,256) | f32 | ✅ |
| prefix 拼接 | — | **(1, 264, 256)** | f32 | ✅ |
| prefix pad_mask | — | (1,264) | bool | ✅ |
| suffix | state(1,32)+x_t(1,50,32) | **(1, 51, 192)** | f32 | ✅ |
| 联合序列 | — | (1, 315) | — | ✅ |
| att_2d_mask | — | (1,315,315) | bool | ✅ |
| KV cache K | — | **(2层, 1, 264, 2, 128)** | f32 | ✅ |
| v_t | — | **(1, 50, 32)** | f32 | ✅ |
| 最终动作 | — | **(1, 50, 32)** | f32 | ✅ |

**语义检查**：
- `1176 = 3 × 2 × 14 × 14`（Conv3d 展平）✅
- `64 = 256 / 4`（spatial merge）✅
- `264 = 192 + 72`（视觉+语言）✅
- `51 = 1 + 50`（state + action）✅
- `315 = 264 + 51` ✅
- ⚠️ **patch 序列的元素顺序语义与真实 processor 不同（P9）**

---

## 6. 计算规模缩小分类

### A 类（允许的工程缩小）—— 占绝大多数
| 项 | 原版 | 教学版 |
|---|---|---|
| VLM 层数 | 36 | 2 |
| VLM hidden | 2048 | 256 |
| Expert hidden | 768 | 192 |
| Vision hidden/layers | 1280 / 32 | 128 / 2 |
| batch / 数据量 / 步数 | 32 / 数万 / 20000 | 4 / 256 / 数百 |

### B 类（可能改变核心原理）—— 需重点审视
| 项 | 判定 |
|---|---|
| tokenizer 字符级替代 | ✅ 允许（已声明，不改变融合机制） |
| Muon 简化 | ✅ 允许（不影响前向） |
| Vision 窗口注意力缺失 | ⚠️ 已声明简化，可接受但须计入结论 |
| **Vision 位置编码缺失** | ❌ **不允许**（P2-b，删除了原版关键机制） |
| **patch 顺序不同** | ⚠️ 需修正（P9） |
| **多出 pos_embed** | ⚠️ 需删除（P10） |

---

## 7. 笔记本运行能力（实测）

| 项 | 实测值 |
|---|---|
| CPU 运行 | ✅ 4 线程 |
| 内存峰值 | **0.31 GB**（单样本推理）/ 0.71 GB（含训练） |
| 推理耗时 | **124 ms/次**（10 步去噪，含 prefix cache） |
| Batch=1 前向 | ✅ 正常 |
| 端到端流程完整性 | ✅ 8 个环节全部真实执行 |
| GPU | 非必需（纯 CPU 可跑） |

---

## 8. 评分（满分 100）

| 维度 | 得分 | 证据等级 | 扣分理由 |
|---|---|---|---|
| **核心算法机制一致性** | **62** | A | P2-b：2D-RoPE 完全未执行，Vision 丧失空间感知（核心机制缺失） |
| 整体架构一致性 | 88 | A | 模块划分与连接正确；多出 pos_embed（P10） |
| 数据流向一致性 | 85 | A | 流向正确；patch 顺序与真实 processor 不符（P9） |
| Tensor Shape 与语义一致性 | 92 | A | Shape 全对；但「形状对 ≠ 机制对」（P2-b 证明） |
| 训练流程一致性 | 90 | A | 梯度裁剪/优化器分组/loss 归约一致 |
| 推理流程一致性 | 96 | A | KV cache + Euler 与上游一致，误差 1.8e-07 |
| 教学化工程缩小合理性 | 80 | A | 大部分合理；含一处不该删的机制（P2-b）和一处多余参数（P10） |
| 笔记本运行能力 | 98 | A | 0.31GB / 124ms，完全满足 |

**加权总分：约 84 / 100**
（核心机制权重最高，故虽总分尚可，仍判**不通过**）

---

## 9. 最终验收结论

> ## ❌ **不通过**
>
> **存在改变核心算法机制的情况**：Vision Encoder 完全丧失了 2D 位置编码。

**不通过的具体依据**：
1. 2D-RoPE 代码存在但**从未被调用**（`self.rotary_emb(` 调用次数 = 0），
   Vision Transformer 退化为无位置感知的置换等变网络
2. 该问题在上一轮被宣称「已修复」，实际未生效 —— **声明与事实不符**
3. 回归测试体系不含机制执行检查，无法检出此类问题

**同时确认的正面结果**：
- P1（embedding 缩放）、P4（KV cache）、P5（3D mask）经独立执行验证**确实已正确修复**
- 双流注意力、掩码、flow matching、loss 归约、推理流程均与原版一致

---

## 10. 下一轮修复清单（待确认后再动手）

按严重度排序，**本轮不修改代码**：

### 必须修复

| # | 问题 | 文件:函数 | 原版依据 | 修改建议 |
|---|---|---|---|---|
| 1 | **2D-RoPE 死代码** | `model.py::VisionEncoder.forward` | `qwenvl_in_vla.py:466-497` | 在 forward 中计算 `cos/sin` 并传入每个 block |
| 2 | **RoPE 维度错误** | `model.py::VisionRotaryEmbedding.__init__` | `qwenvl_in_vla.py:344` `head_dim//2` | `dim_half` 改为 `head_dim // 2`（=64） |
| 3 | **回归不含机制检查** | `regression.py` | — | 增加「打乱 patch 顺序输出必须改变」的置换等敏检验 |

### 建议修复

| # | 问题 | 文件:函数 | 原版依据 | 修改建议 |
|---|---|---|---|---|
| 4 | patch 顺序与真实 processor 不符 | `data.py::to_patch_sequence` | `Qwen2VLImageProcessor._preprocess:114-125` | 改为 2×2 分组顺序；merge 改 `reshape(-1,4,h)` |
| 5 | 多余的 pos_embed | `model.py::VisionEncoder` | `qwenvl_in_vla.py:330-356`（无此参数） | 删除，位置信息只靠 2D-RoPE |

### 可保留（已声明的 B 类）

| # | 项 | 说明 |
|---|---|---|
| 6 | Vision 窗口注意力 | global-local 混合未复现，需在结论中体现 |
| 7 | tokenizer 替代 | 已声明 |
| 8 | Muon 简化 | 已声明 |

---

## 11. 方法论提醒

本轮最重要的教训不是「发现了一个 bug」，而是：

> **「上一轮说修好了」不等于「修好了」。**
> **「代码里有这段」不等于「这段被执行了」。**
> **「Shape 对得上」不等于「机制正确」。**

P2 的代码、注释、类名、文档全都齐全，`verify_dims` 与 `regression` 全部通过，
但 `grep -c 'self.rotary_emb(' = 0` —— 它从未运行过一次。

这也说明：**回归测试必须做「机制级」验证**（如置换等变性检验），
而不能只做「形状级」验证。前者能发现死代码，后者不能。
