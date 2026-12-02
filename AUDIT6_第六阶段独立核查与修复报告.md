# 第六阶段：再次独立核查与修复报告

- 对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 前序：第五阶段 96 分（有条件通过）
- 本轮方式：**独立重读 + 直接加载上游源码做逐函数数值对比**
- 日期：2026-12-02

---

## 0. 本轮结论

> # 发现 2 项新问题（1 项严重），已全部修复
> **v1：未发现新问题；v2：发现 M-RoPE 缺失 + AdaRMSNorm 表示不一致**

| 编号 | 问题 | 版本 | 严重度 | 状态 |
|---|---|---|---|---|
| **P19** | v2 用普通 1D RoPE，上游用 **M-RoPE（3 通道）** | v2 | 🔴 高 | ✅ 已修 |
| **P18** | AdaRMSNorm 的初始化与公式写法与上游不一致 | v2 | 🟠 中 | ✅ 已修 |

**v1 本轮未发现新问题**——这是五轮以来第一次 v1 通过独立审查。

---

## 1. 本轮采用的新审计手段：直接加载上游源码对比

前五轮的对比是「读上游代码 + 手工推断」。本轮改为**直接 import 上游源码模块**，
与教学版函数做逐位数值对比——这是最强的验证手段。

```python
spec = importlib.util.spec_from_file_location(
    "up_utils", ".../vla/lingbot-vla/lingbotvla/models/vla/pi0/utils.py")
up = importlib.util.module_from_spec(spec); spec.loader.exec_module(up)
```

结果：

| 函数 | 对比对象 | 结果 |
|---|---|---|
| `apply_rope` | 上游 `pi0/utils.apply_rope` | **max\|diff\| = 0.000e+00** |
| `make_att_2d_masks` | 上游同名函数 | **完全相等 = True** |
| `create_sinusoidal_pos_embedding` | 上游同名函数 | **max\|diff\| = 0.000e+00** |
| `sample_beta` | 上游同名函数 | **max\|diff\| = 0.000e+00**（同种子） |
| `RMSNorm` | 上游 `Qwen2RMSNorm` | **max\|diff\| = 0.000e+00** |
| `VisionRotaryEmbedding` | 上游 `Qwen2_5_VisionRotaryEmbedding` | **max\|diff\| = 0.000e+00** |

**六项核心数学函数全部逐位一致。**

---

## 2. P19：v2 缺失 M-RoPE（本轮最严重）

### 原版依据

`modeling_lingbot_vla_v2.py:275-277`：
```python
def apply_mrope(self, query_states, key_states, position_ids):
    position_embeddings = self.qwenvl.model.language_model.rotary_emb(query_states, position_ids)
    return apply_rotary_pos_emb(query_states, key_states, *position_embeddings, unsqueeze_dim=2)
```

而 `position_ids` 是 **3D**（`_build_full_position_ids`，同文件 741-750）：
```python
suffix_position_ids = suffix_1d.unsqueeze(0).expand(3, -1, -1)   # ← 3 个通道
return torch.cat([prefix_position_ids, suffix_position_ids], dim=-1)
```

prefix 的 3D 位置 id 来自 Qwen3-VL 的 `get_rope_index`（`build_prefix_position_ids`，265-273），
即 **M-RoPE（Multimodal RoPE）**：temporal / height / width 三个通道分别编码。

### 教学版原实现（错误）

用的是普通 1D RoPE：
```python
position_ids = torch.cumsum(pad_masks, dim=1) - 1     # (B, L) 一维
q = apply_rope(q, position_ids)
```

**这是机制缺失**，不是规模缩小。M-RoPE 是 Qwen-VL 系列让语言模型感知图像
2D 结构的核心设计（与 Vision 的 2D-RoPE 是两套不同机制）。

### 修复

1. 新增 `MRotaryEmbedding`：接受 `(3,B,L)` 位置 id → `(3,B,L,head_dim)` 的 cos/sin
2. 新增 `apply_mrope`：按 `mrope_section` 沿 head_dim 切段，第 i 段取第 i%3 通道
3. 新增 `_build_mrope_position_ids`：复刻 `get_rope_index` + `_build_full_position_ids`
   - 图像 token：单帧 `t=0`，`h/w` 为 merge 后 8×8 网格坐标，加当前 offset
   - 每张图后 offset += `max(1, 8, 8) = 8`
   - 文本 token：线性位置，3 通道相同
   - suffix：`prefix_offsets = max(prefix_pos)+1` 之后线性递增，3 通道相同
4. `JointBlockV2` 接受预计算的 cos/sin（与层无关，只算一次）

### 验证（实测输出）

```
3D position_ids: (3, 2, 315)          ✓
图像前 3 token 三通道（按通道显示）:
   通道t: [0, 0, 0]
   通道h: [0, 0, 0]
   通道w: [0, 1, 2]                    ← 行/列正确
文本首 token: [24, 24, 24]             ← 3 相机 × 8 = 24 ✓
suffix 首 token: [96, 96, 96]          ← 文本末 95 + 1 = 96 ✓
```

机制级检验：
```
✓ M-RoPE 模块存在且启用
✓ M-RoPE 被调用（前向崩溃 → 非死代码）
✓ 改变 h 通道位置 → cos 改变（max|diff|=1.9947）
✓ 3 通道相同 vs 不同 → 编码不同（max|diff|=1.9900，证明真 M-RoPE 非 1D）
```

### 证据不足的部分（诚实标注）

`mrope_section` 的**确切数值**无法确认：

- 上游 Qwen2.5-VL 公开配置为 `[16,24,24]`（和为 `head_dim/2 = 64`）
- **Qwen3-VL-4B 的确切值需要 `transformers==4.57.3` 的 `qwen3_vl` 源码**，
  本机为 4.51.3（`ModuleNotFoundError: qwen3_vl`），仓库 requirements 写的是 4.57.3
- 处理方式：**保留 16:24:24 的比例**，按本教学版 `head_dim(16)/2=8` 缩放为 `(2,3,3)`，
  并设为可配置项（`mrope_section`），标注为待确认

因此：**机制已忠实实现，具体频段分配值证据不足。**

---

## 3. P18：AdaRMSNorm 初始化与公式写法不一致

### 原版依据（`modeling_lingbot_vla.py:212-260`）

```python
# DiT style init: gamma.weight=0, gamma.bias=1; ...   ← 注释这么说
nn.init.zeros_(self.gamma.weight)
nn.init.zeros_(self.gamma.bias)      # ← 实际是 0，不是 1！
nn.init.zeros_(self.beta.weight)
nn.init.zeros_(self.beta.bias)
...
hidden_states = (1 + gamma.to(torch.float32)) * hidden_states + beta.to(torch.float32)
```

### 教学版原实现

```python
nn.init.constant_(self.gamma.bias, 1.0)      # ← 1
...
xf = xf * g + b                               # ← 没有 (1+gamma)
```

### 为什么这是问题

**从零训练时两者数值等价**（把「+1」折进 bias），但：
- 加载上游预训练权重时，上游 `gamma.bias=0` → 教学版 `g = 0` → **输出全 0**
- 公式写法不同，不利于逐行对照

### 修复

改为与上游逐字一致：`gamma.bias=0` + `(1 + gamma) * x + beta`。

验证：
```
gamma.bias 初始化: [0.0, 0.0, 0.0]     ✓
初始等价恒等调制: True                  ✓
与上游公式 max|diff|: 0.0               ✓
```

---

## 4. 本轮核查过但确认无问题的项

| 检查项 | 结论 |
|---|---|
| v1 的 1D RoPE | ✅ 上游 v1 确实用 `apply_rope(1D position_ids)`（`modeling_lingbot_vla.py:1303,1709`），教学版正确 |
| v1 `bounds_99` 是否 clamp | ✅ 上游 v1 **不 clamp**，教学版也不 clamp，一致 |
| v2 `bounds_99` / `_woclip` | ✅ 上游 v2 分别 clamp/不 clamp，教学版两者都正确实现 |
| 上游 decoder 残差路径 | ✅ `out_emb = o_proj(att); out_emb += hidden; mlp; += ` 与教学版一致 |
| Vision Conv3d bias | ✅ 上游 `bias=False`，已修 |
| Vision patch 顺序 | ✅ 与真实 `Qwen2VLImageProcessor` 一致 |
| 新维度下 Vision RoPE | ✅ `cos/sin max\|diff\| = 0.00e+00`（head_dim 32 下重验） |
| SwiGLU 三处 | ✅ 全部 `0.00e+00` |
| `use_mrope=False` 回退路径 | ✅ 可用（保留 1D 对照能力） |

---

## 5. 修复前后对比

| 项 | v1 | v2 |
|---|---|---|
| 位置编码（主模型） | 1D RoPE（已正确） | 1D → **M-RoPE（3 通道）** |
| AdaRMSNorm | 无 | 表示不一致 → **与上游逐字一致** |
| 参数量 | 4.00 M | 5.32 M |
| 推理耗时 | 40 ms | 141 ms |
| 峰值内存 | 0.26 GB | 0.27 GB |
| 训练 200 步 loss | 0.379 | 0.816 |

---

## 6. 全面验收

| 检查 | v1 | v2 |
|---|---|---|
| `verify_dims`（含 M-RoPE 维度） | ✅ | ✅ |
| `regression`（10 项） | ✅ | ✅ |
| `mechanism_check`（含 M-RoPE 机制级） | ✅ | ✅ |
| `moe_check` | — | ✅ |
| 上游源码逐函数数值对比（6 项） | ✅ 全 0.0 | ✅ |
| 训练收敛 | ✅ 1.05→0.379 | ✅ 0.95→0.816 |

---

## 7. 评分更新

| 维度 | 第五阶段 | 本阶段 |
|---|---|---|
| 核心算法机制一致性 | 97 | **98**（v2 补齐 M-RoPE） |
| 整体架构一致性 | 97 | **98** |
| 数据流向一致性 | 93 | **95**（3D position_ids 流通） |
| Tensor Shape 与语义 | 96 | **97** |
| 训练流程一致性 | 91 | 91 |
| 推理流程一致性 | 96 | 96 |
| 教学化缩小合理性 | 95 | 95 |
| 笔记本运行能力 | 98 | 98 |
| **加权总分** | **96** | **97** |

---

## 8. 结论

> # ✅ **有条件通过（97 / 100）**

### 本轮消除的 C 类问题
1. v2 缺失 M-RoPE → 已按 Qwen-VL 机制实现（3 通道 + section 选择）
2. AdaRMSNorm 表示不一致 → 已与上游逐字一致（可加载预训练权重）

### 仍为「有条件」的保留项

| 项 | 性质 |
|---|---|
| **Qwen3-VL 的 `mrope_section` 确切值** | **证据不足**（需 transformers 4.57.3 源码，本机无） |
| Qwen3-VL-4B 真实头数 | **证据不足** |
| 论文中 MoE / AdaRMSNorm 公式表述 | **证据不足**（未逐页核对 PDF） |
| 预训练阶段细节 | **证据不足** |
| 上游 flex_cached / robby_moe kernel 数值行为 | **证据不足**（外部 kernel） |
| Vision 窗口注意力（`fullatt_block_indexes`） | B 类简化，未复现 |
| tokenizer 字符级替代 | B 类简化 |
| Muon 简化 | B 类简化 |
| v2 推理 KV cache | B 类简化，未实现 |

### 关于「已修复」的边界声明

本轮 P19 的修复是**机制级忠实**（3D 通道 + section 切分 + 位置 id 构造语义），
但 `mrope_section` 的**具体数值**属证据不足，已在 config 中显式标注。
因此准确表述是：

> **M-RoPE 机制已实现并验证真实生效；其频段分配参数待上游源码确认。**

这与「已完全复现原版」是不同强度的结论，不应混淆。

---

## 9. 六轮审计的完整轨迹

| 轮次 | 独立手段 | 发现 |
|---|---|---|
| 一 | 逐行读码 | P1 缩放写反、维度算错 |
| 二 | 执行验证 | P4 推理无 KV cache |
| 三 | **桩替换** | P2-b **RoPE 是死代码**（从未执行） |
| 四 | 独立重算 | （修复验证） |
| 五 | **模块内部结构对照** | P14 **FFN 全部不是 SwiGLU**、P16/P17 宽度比例 |
| 六 | **直接加载上游源码逐函数对比** | P19 **v2 缺失 M-RoPE**、P18 AdaRMSNorm 表示 |

每一轮都用了**新的验证手段**，也因此发现了前一轮手段的盲区：

- 「读代码」看不出「没被执行」→ 桩替换解决
- 「形状对比」看不出「内部结构不同」→ 结构对照解决
- 「结构对照」看不出「公式细节不同」→ 直接加载上游源码对比解决

**结论仍不宣称「完全一致」**，因为在当前手段下：
- 可直接加载对照的模块已达 0.0 偏差
- 但 Qwen3-VL 侧（M-RoPE section、头数）因依赖新版本 transformers 而**无法本地对照**
