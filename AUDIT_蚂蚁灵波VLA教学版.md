# 蚂蚁灵波 VLA 教学版 —— 原理一致性与架构复现审计报告

- 审计对象：`learn_lingbot_vla`（对应 LingBot-VLA **v1**）、`learn_lingbot_vla_v2`（对应 **v2**）
- 基准（原版）：`vla/lingbot-vla`、`vla/lingbot-vla-v2`（仓库内已 subtree 合入的上游官方代码）
- 审计方式：**逐行对照上游源码**，每个结论标注文件:行号，可复查
- 审计日期：2026-12-02
- 审计立场：不以「能跑通」「shape 对得上」作为原理一致的依据
- **修复状态**：P1/P2/P3 已修复并数值复核，P4/P5 已新修复。
  详见 [`FIXES_修改追踪记录.md`](FIXES_修改追踪记录.md)
- **本文档为首次审计的原始记录**，第 0 节结论是修复前的状态；
  修复后的结论见第 11 节

---

## 0. 最终结论（先说结果）

> ### 修复前结论：**③ 整体架构相似，但核心算法存在差异**
> ### 修复后结论：**② 核心原理一致，但部分实现存在教学化替代**（见第 11 节）

具体拆分：

| 范围 | 结论 |
|---|---|
| **v1 教学版** | 核心原理基本一致，**存在 2 处必须修正的原理性偏差**（图像 embedding 缩放、Vision Encoder 内部机制），其余为可接受的工程缩小 |
| **v2 教学版** | 核心原理基本一致，**存在 1 处教学版自己发明的实现**（VLM 与 expert 头数不等仍强行拼接），该处**偏离原版实现方式** |

**不能判定为「原理一致，只有工程规模缩小」**，原因见问题清单 P1/P2/P3。

---

## 1. 审计方法与证据边界

### 1.1 依据材料
- 原版代码：`vla/lingbot-vla`（v1）、`vla/lingbot-vla-v2`（v2），均为官方仓库 clone，本次审计逐行阅读
- 依赖库：`lerobot` 的 `delta_window` / `_get_query_indices`（chunk 截断语义）

### 1.2 证据不足的部分（明确标注）
| 项目 | 状态 | 原因 |
|---|---|---|
| 原版论文 PDF 中关于 MoE 路由、AdaRMSNorm 的公式描述 | **证据不足** | 仓库内 PDF 未逐页核对（`assets/*.pdf`），本报告只以**代码**为准 |
| Qwen3-VL-4B 真实的 `num_attention_heads` | **证据不足** | 仓库内无 tokenizer/model config 实文件，需下载权重才能确认。见 P3 |
| 原版预训练（pretrain）阶段的训练细节 | **证据不足** | 仓库只提供 post-training 配置 |
| 上游 v2 的 `flex_cached` 注意力在其自定义 kernel 内的精确数值行为 | **证据不足** | 依赖外部 `robby_moe` / flex kernel，未在本机运行 |

---

## 2. 整体架构对照表

### 2.1 v1

| 模块 | 原版实现位置 | 教学版实现位置 | 架构一致 | 备注 |
|---|---|---|---|---|
| Vision Encoder | `qwenvl_in_vla.py::Qwen2_5_VisionTransformerPretrainedModel` | `model.py::VisionEncoder` | **部分** | 见 P2：缺 2D-RoPE、窗口注意力 |
| patch embed | `Qwen2_5_VisionPatchEmbed`（Conv3d [2,14,14]） | `VisionEncoder.patch_embed`（Conv3d [2,14,14]） | ✅ 一致 | 1176 维语义完全对齐 |
| Patch Merger (spatial merge) | `Qwen2_5_VLPatchMerger`（LN→Linear→GELU→Linear） | `merge_norm + merge_proj`（LN→Linear→GELU→Linear） | ✅ 一致 | 顺序正确（先 norm 再拼接） |
| Language embedding | `qwenvl.model.embed_tokens` | `lang_embed = nn.Embedding` | ✅ 结构一致 | tokenizer 本身为替代实现，见 P6 |
| **img/lang embedding 缩放** | **无缩放**（LingBotVLA 路径） | **有 `* 1/sqrt(vlm_hidden)`** | ❌ **不一致** | 见 P1 |
| 双流联合注意力 | `QwenvlWithExpertModel.forward` | `JointBlock` | ✅ 一致 | 序列维 cat + 共享注意力 |
| Action Expert | `qwen_expert`（Qwen2 层） | `JointBlock.exp_*`（Qwen2 层） | ✅ 一致 | 含 GQA |
| Action Head | `action_out_proj` (proj_width→max_action_dim) | `action_out_proj` | ✅ 一致 | |
| Action Chunking | chunk_size=50，一次预测 50 步 | 同 | ✅ 一致 | |
| Loss | `L1_fm`：`F.l1_loss(u_t, v_t)` | `F.l1_loss(u_t, v_t)` | ✅ 一致 | |
| 推理去噪 | Euler，`dt=-1/num_steps`，10 步 | 同 | ✅ 一致 | 但 KV cache 缺失，见 P4 |

### 2.2 v2

| 模块 | 原版 | 教学版 | 一致 | 备注 |
|---|---|---|---|---|
| MoE 动作专家 | `Qwen2TokenMoeBlock` | `MoEFFN` | ✅ 一致 | sigmoid/top-k/scaling/z-loss 均实现 |
| AdaRMSNorm 时间注入 | `AdaRMSNorm` + `replace_lnorm_with_adanorm` | `AdaRMSNorm` | ✅ 一致 | 含 DiT 初始化 |
| **两路口径的 attention 拼接** | VLM 与 expert **必须同 head 数**才能 `cat(dim=1)` | VLM 被线性投影到 32 头空间 | ❌ **偏离** | 见 P3 |
| woclip 归一化 | `bounds_99_woclip` | 同 | ✅ 一致 | |
| vlm_causal | `att_masks` 全 1 | 同 | ✅ 一致 | |
| Muon 优化器 | `lingbotvla/optim` | `train.py::Muon`（简化 NS 迭代） | ⚠️ 近似 | 见 P7 |
| joint_mask 形状 | **3D** `(B, chunk, dim)` | 2D `(B, dim)` 后 expand | ⚠️ 语义等价 | 见 P5 |

---

## 3. 完整数据流向图

### 3.1 原版 v1（训练前向）

```
┌─────────────────────────────────────────────────────────────┐
│ 原始数据 (LeRobot v3.0)                                      │
│   observation.images.cam_high / cam_left_wrist / cam_right_wrist
│   observation.state (14 维原始)                              │
│   action chunk (50 帧, 14 维)                                │
│   task: "pick up ..."                                       │
└───────────────┬─────────────────────────────────────────────┘
                │ FeatureTransform.apply()
                ▼
┌─────────────────────────────────────────────────────────────┐
│ images:  resize_with_pad → 224×224                          │
│          → Qwen2_5_VLImageProcessor                         │
│          → (3 cam, 256 patch, 1176)   ★不是 RGB 图           │
│ state:   逐关节 normalize → pad 到 joints_max_dim → cat = 16 │
│          → pad 到 max_state_dim=32                          │
│ actions: 逐关节 normalize → pad → cat = 16                  │
│          → (50, 32)                                         │
│ joint_mask: [T×12, F×2, T×2, F×18]  (32 维)                 │
│ lang_tokens: <bos> + BPE + padding → (72,)                  │
└───────────────┬─────────────────────────────────────────────┘
                ▼
┌─────────────────────────────────────────────────────────────┐
│ embed_prefix()                                              │
│  per-cam: (256,1176) → Conv3d(2,14,14) → (256, h_vis)       │
│         → +pos_emb → N×ViTBlock(2D-RoPE + window attn)      │
│         → PatchMerger(spatial 2×2) → (64, 2048)             │
│         ★ 无额外缩放（LingBotVLA 路径）                      │
│  cat 3 cam → (192, 2048)                                    │
│  lang: (72,) → embed_tokens → (72, 2048)  ★ 无缩放          │
│  embs = cat → (b, 264, 2048)                                │
│  pad_masks = cat([img_masks.repeat(64), lang_masks]) → (264)│
│  att_masks = zeros(264)   # 双向                            │
├─────────────────────────────────────────────────────────────┤
│ embed_suffix()                                              │
│  state (32) → state_proj → (1, 768)                         │
│  time → sinusoidal(4e-3,4.0) → (1024→768)                   │
│  x_t (50,32) → action_in_proj → (50,768)                    │
│  cat([action_emb, time_emb]) → MLP_in → SiLU → MLP_out      │
│  embs = cat([state_emb, action_time_emb]) → (51, 768)       │
│  att_masks[:2] = True                                       │
└───────────────┬─────────────────────────────────────────────┘
                ▼
┌─────────────────────────────────────────────────────────────┐
│ make_att_2d_masks(pad_masks(315), att_masks(315))           │
│   cumsum[j] <= cumsum[i]  →  (315, 315) 因果掩码            │
│ position_ids = cumsum(pad_masks) - 1  → (315)               │
└───────────────┬─────────────────────────────────────────────┘
                ▼
┌─────────────────────────────────────────────────────────────┐
│ 36 × 联合层                                                  │
│   q_vlm = W_q·LN(vlm_x)  → (b,264,16,128)   [VLM:16头]      │
│   q_exp = W_q·LN(exp_x)  → (b,51, 16,128)   [Expert:16头]   │
│   q = cat(q_vlm, q_exp, dim=1) → (b,315,16,128)  ★头数须相同 │
│   q,k = apply_rope(q,k, position_ids)                       │
│   attn = softmax(QKᵀ/√D + mask) V                           │
│   拆回两路 → 各自 o_proj + 残差 + FFN                        │
└───────────────┬─────────────────────────────────────────────┘
                ▼
┌─────────────────────────────────────────────────────────────┐
│ suffix_out = exp_out[:, -50:]  → (b,50,768)                 │
│ v_t = action_out_proj(suffix_out) → (b,50,32)               │
│ losses = L1(u_t, v_t)          u_t = noise - actions        │
│ loss_vla = losses[joint_mask] .mean()   ★只算真实 14 维      │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 教学版 v1 的差异点（标在此图上）

| 节点 | 差异 | 影响 |
|---|---|---|
| PatchMerger 输出 | 多乘 `1/sqrt(vlm_hidden)` | **P1 原理偏差** |
| ViTBlock 内部 | 无 2D-RoPE、无窗口注意力 | **P2 机制简化** |
| 推理时循环 | 每步重算整个 prefix | **P4 效率差异**（不影响数学） |
| tokenizer | 字符 hash 替代 BPE | P6 可接受 |

---

## 4. 模块级维度对照表（重点章节）

### 4.1 v1 数据维度

| 张量 | 原版 | 教学版 | 一致 | 语义一致性 |
|---|---|---|---|---|
| `images` | `(3, 256, 1176)` | `(3, 256, 1176)` | ✅ | 语义一致：都是 Conv3d 的展平 patch |
| `img_masks` | `(3,)` bool | `(3,)` bool | ✅ | |
| `state` | `(32,)` | `(32,)` | ✅ | 16 内容 + 16 pad |
| `actions` | `(50, 32)` | `(50, 32)` | ✅ | |
| `lang_tokens` | `(72,)` int64 | `(72,)` int64 | ✅ | |
| `joint_mask` | `(32,)` 带空洞 | `(32,)` 带空洞 | ✅ | `[T×12,F×2,T×2,F×18]` |
| `x_t/u_t/v_t` | `(50,32)` | `(50,32)` | ✅ | |
| `loss` | `(B,50,32)`→masked mean | 同 | ✅ | |

### 4.2 v1 模型内部维度

| 项 | 原版 | 教学版 | 判定 |
|---|---|---|---|
| VLM hidden | 2048 | 256 | ✅ 工程缩小 |
| Expert hidden (proj_width) | 768 | 192 | ✅ 工程缩小 |
| VLM heads × head_dim | 16 × 128 = 2048 | 16 × 128 = 2048 | ✅ **一致（未缩）** |
| Expert heads × head_dim | 16 × 128 = 2048 | 16 × 128 = 2048 | ✅ 一致 |
| VLM 层数 | 36 | 2 | ✅ 工程缩小 |
| prefix 长度 | 264 | 264 | ✅ **一致** |
| suffix 长度 | 51 | 51 | ✅ **一致** |
| 序列总长 | 315 | 315 | ✅ **一致** |
| patch 数/相机 | 256 | 256 | ✅ 一致 |
| tokens/相机 | 64 | 64 | ✅ 一致 |
| chunk_size | 50 | 50 | ✅ 一致 |

### 4.3 v2

| 张量 | 原版 | 教学版 | 一致 |
|---|---|---|---|
| images | `(3,256,1176)` | `(3,256,1176)` | ✅ |
| state / actions | `(55,)` / `(50,55)` | 同 | ✅ |
| **joint_mask** | **`(B,50,55)` 3D** | **`(B,55)` 2D** | ⚠️ 形状不同，语义等价（见 P5） |
| expert heads | 32 | 32 | ✅ 数值一致 |
| VLM heads | 证据不足（推测 16 或 32） | 16 | ⚠️ 见 P3 |

---

## 5. 核心算法机制保留情况

| 机制 | 状态 | 说明 |
|---|---|---|
| flow matching（`x_t=ta+(1-t)n`, `u=n-a`） | **完整保留** | 逐字一致 |
| Beta(1.5,1.0) 时间采样 | **完整保留** | `sample_beta` 逐字复刻 |
| 双流联合注意力（序列维拼接） | **完整保留** | 机制一致 |
| GQA（16 q / 2 kv） | **完整保留** | |
| π0 式注意力掩码（cumsum 规则） | **完整保留** | `make_att_2d_masks` 逐字复刻 |
| `joint_mask` 只算真实维 | **完整保留** | |
| Euler 10 步去噪 | **完整保留** | 数学一致 |
| spatial merge 2×2 → 64 token | **完整保留** | |
| Conv3d(2,14,14) patch embed | **完整保留** | |
| **图像 embedding 缩放** | **发生偏差** | P1 |
| **ViT 内部 2D-RoPE / 窗口注意力** | **被简化** | P2 |
| **KV cache（推理）** | **未实现** | P4（仅效率） |
| BPE tokenizer | **被替代** | P6（可接受） |
| MoE（v2） | **完整保留** | 含 fp32 gate、scaling、z-loss |
| AdaRMSNorm（v2） | **完整保留** | 含 DiT 初始化 |
| woclip 归一化（v2） | **完整保留** | |
| **v2 头数不等时的拼接** | **教学版自定义** | P3 |

---

## 6. 问题清单（按严重度排序）

### 🔴 P1 — 图像/语言 embedding 缩放与原版相反（v1、v2 均有）

**位置**：`learn_lingbot_vla/tinyvla/model.py:175`、`:210`
```python
self.scale = 1.0 / math.sqrt(cfg.vlm_hidden)   # ← 教学版
...
return x * self.scale                          # PatchMerger 之后
```

**原版依据**：训练实际走的 `LingbotVlaPolicy → FlowMatching`（`modeling_lingbot_vla.py:1372,1391`）路径，
其 `embed_prefix`（`modeling_lingbot_vla.py:1549-1600`）**没有任何缩放**：

```bash
$ awk 'NR>=1548 && NR<=1600' modeling_lingbot_vla.py | grep 'sqrt\|*='
# (空)
```

而**不是**训练路径的 `modeling_pi0.py`（PaliGemma 版）里才有：
```python
# modeling_pi0.py:363   图像：除以 sqrt(text_hidden)
image_features = image_features / (self.config.text_config.hidden_size**0.5)
# modeling_pi0.py:1948  再乘回 sqrt(hidden)
img_emb = img_emb.to(dtype=dtype) * (img_emb.shape[-1] ** 0.5)
# modeling_pi0.py:1955  语言也乘 sqrt(hidden)
lang_emb = lang_emb.to(dtype=dtype) * np.sqrt(lang_emb.shape[-1])
```
净效果在 PaliGemma 路径上是 `× sqrt(hidden) / sqrt(hidden) = 1`，
教学版却只保留了「除以 sqrt」。

**对原理一致性的影响**：**中等偏高**。
这是**加性常数级的数值语义偏差**，不改变网络拓扑，但改变了
「视觉/语言特征进入 LLM 前的尺度」——而这正是跨模态融合的关键超参。
原版 Qwen 路径依赖 `embed_tokens` 与 vision merger 的天然尺度匹配，
教学版人为压低了视觉特征 1/16（vlm_hidden=256 时），会改变融合时的梯度分配。

**必须修改**：删除 `self.scale`，或明确改为「与原版一致 = 不缩放」。

---

### 🟠 P2 — Vision Encoder 内部机制被简化（缺 2D-RoPE 与窗口注意力）

**位置**：`tinyvla/model.py::_VisionBlock`

**原版依据**：`qwenvl_in_vla.py`
- `Qwen2_5_VisionRotaryEmbedding` + `rot_pos_emb(grid_thw)`：**2D 旋转位置编码**（h/w 两维分别编码）
- `get_window_index()` / `fullatt_block_indexes=[7,15,23,31]`：**窗口注意力**与**全局注意力的混合**
- `temporal_patch_size=2` 的时序处理

教学版只用 `nn.Parameter` 可学习绝对位置编码 + 全序列注意力。

**影响**：**中等**。
保留了「patch → ViT → merge → 64 token」的**数据流与维度**，
但 ViT 内部的位置建模方式与注意力感受野机制不同。
对「理解整体架构」影响不大，对「复现 ViT 行为」影响明显。

**建议**：至少实现 2D-RoPE（约 20 行），窗口注意力可在文档中标注为简化。
这不是必须修改项，但**必须显式说明**。

---

### 🔴 P3 — v2：VLM 与 Expert 头数不等仍强行拼接（教学版自定义实现）

**位置**：`learn_lingbot_vla_v2/tinyvla2/model.py:348-360`
```python
inner = H * D                      # H = action_num_attention_heads = 32
self.vlm_q = nn.Linear(cfg.vlm_hidden, inner)     # ← 把 VLM 也投到 32 头
qv = self.vlm_q(n1v).view(b, lv, H, D)           # (b,264,32,128)
qe = self.exp_q(n1e).view(b, le, H, D)           # (b,51, 32,128)
q = torch.cat([qv, qe], dim=1)                   # 能拼上
```

**原版依据**（`modeling_lingbot_vla_v2.py:331-355`）：
```python
q, k, v = models[i].layers[layer_idx](hidden_states, compute_kqv=True, ...)
query_states.append(q.float())
query_states = torch.cat(query_states, dim=1)     # ★ dim=1 是序列维
```
`q` 的形状是 `(B, L, num_heads, head_dim)`。`cat(dim=1)` 只允许第 1 维不同，
**第 2 维（num_heads）必须相等**。实测：

```
❌ cat 失败: Sizes of tensors must match except in dimension 1.
   Expected size 16 but got size 32
```

而 v2 配置里 `action_num_attention_heads: 32`（robotwin.yaml、`configuration_lingbot_vla.py:185`），
VLM 侧是 Qwen3-VL-4B 的原生头数。**两者要么本来就相等，要么上游另有隐情**
（例如 VLM 侧 head_dim 不是 128、或我未找到对齐层）。
这一点我**证据不足**（见 1.2）。

**教学版的做法是错的**，无论上游真相如何：
- 若是「上游两者本就相等」→ 教学版把 VLM 投影到 32 头是**凭空增加了一个不属于原版的全连接层**，改变了 VLM 的注意力几何。
- 若是「上游确实不等」→ 那上游必有对齐机制，教学版没复现。

**影响**：**高**。这是唯一一处「教学版自己发明了原版没有的计算」，直接改变
跨模态注意力的头分组结构，属于**改变核心算法实现**。

**必须修改**：把 `vlm_num_heads` 与 `action_num_attention_heads` 设为同一值
（以 v1 的做法为准：两者共享 16 头），并在文档中说明 v2 的 32 头是
「若上游确认两者相等则可整体改为 32」。或者标注为**未验证**并降级该结论。

---

### 🟡 P4 — 推理未使用 KV cache（不影响数学，影响效率与「推理流程一致性」）

**位置**：`tinyvla/model.py::sample_actions`

**原版**（`modeling_lingbot_vla.py::sample_actions`）：
```python
# 先算一次 prefix 的 KV cache
_, past_key_values = self.qwenvl_with_expert.forward(
    ..., inputs_embeds=[prefix_embs, None], use_cache=self.config.use_cache,
    fill_kv_cache=True)
# 循环里只前向 suffix
```
教学版每步都 `embed_prefix` + 跑完整 315 长度联合注意力。

**影响**：**低（数学等价）**。两者计算出的 `v_t` 数学上相同，
但原版推理的核心优化（prefix 只算一次）没有体现。作为「推理流程教学」略有缺失。

**建议**：非必须，但可在文档标注。

---

### 🟡 P5 — v2 joint_mask 形状 2D vs 原版 3D

**位置**：`learn_lingbot_vla_v2/tinyvla2/data.py`、`train.py::compute_loss`

**原版**（`modeling_lingbot_vla_v2.py:1291-1298`）：
```python
assert len(joint_mask.shape) == 3
masked_losses = losses * joint_mask
loss_vla = masked_losses.sum() / joint_mask.sum().clamp(min=1)
```
原版数据侧构造（`data/vla_data/utils.py:611`）：
```python
chunk_joint_mask = action_joint_mask.clone().unsqueeze(0).repeat(self.chunk_size, 1)
```
即 `(chunk, dim)` → `(B, chunk, dim)`，**每步重复同一 mask**。

教学版用 2D `(B, dim)` 再 `unsqueeze(1).expand()`。**数学完全等价**，
但形状语义与原版不同，且原版支持逐 chunk 步变化的 mask（为 `loss_type` 带 `repeat` 预留）。

**影响**：**低**。属于实现形式差异。
**建议**：改为 3D 以严格对齐，成本很低。

---

### 🟢 P6 — tokenizer 为替代实现（可接受，已声明）

`SimpleTokenizer` 用字符 hash 替代 BPE。输出形状与 padding 语义一致，
但**词元语义完全不同**。教学版已在 docstring 中声明，且不影响「数据流向与维度」的学习目标。
**判定：可接受的工程替代**。

### 🟢 P7 — Muon 优化器为简化实现

`train.py::Muon` 实现了 Newton-Schulz 正交化 + momentum，
但分组策略、`routed_scaling` 交互等与上游 `lingbotvla/optim` 可能有差异。
**影响：低**（优化器不改变前向原理）。**标注为近似**。

### 🟢 P8 — 上游 `action_is_pad` 未参与 loss（教学版恰好一致）

已核实：v1 `LingBotVLA.forward` 与 v2 `forward` 都接收 `action_is_pad` 但
**loss 计算中未使用**。教学版不实现该屏蔽逻辑，**与上游一致**。
但「episode 末尾 chunk 截断产生重复伪标签」这一数据流向知识未讲解，
属于**教学完整性缺失**，非原理错误。

---

## 7. 教学化简化分类（按你的 A/B/C/D 框架）

| 类别 | 条目 |
|---|---|
| **A. 不改变原理的工程缩小** | 参数量（9.09M/13.79M）、层数 36→2、hidden 2048→256、768→192、batch、数据量、合成数据、CPU |
| **B. 不改变整体框架但改变计算实现** | P6 tokenizer 替代、P7 Muon 简化、P4 无 KV cache、P5 joint_mask 2D、P8 action_is_pad 未讲解、全序列注意力替代窗口注意力 |
| **C. 改变核心算法原理的简化** | **P1 图像 embedding 缩放**（改变跨模态融合尺度）、**P2 缺 2D-RoPE**（改变 ViT 位置建模）、**P3 v2 头数不等仍拼接**（改变跨模态注意力结构） |
| **D. 无法判断，需要补充原版资料** | Qwen3-VL-4B 真实头数（决定 P3 的性质）、论文中 MoE/AdaRMSNorm 公式、预训练阶段细节、上游自定义 kernel 数值行为 |

---

## 8. 必须修改 vs 可以保留

### 必须修改（影响原理一致性）
1. **P1**：删除 `VisionEncoder` 的 `self.scale`（或改为显式不缩放）。**约 3 行**。
2. **P3**：v2 中把 `vlm_num_heads` 与 `action_num_attention_heads` 统一；
   若无法确认上游，则**降低 v2 结论等级**并在 README 标注「头数配置未经证实」。

### 建议修改（提升保真度）
3. **P2**：补 2D-RoPE（约 20 行）；窗口注意力在文档中声明为简化。
4. **P5**：v2 joint_mask 改 3D，严格对齐。
5. **P4/P8**：文档补充 KV cache 与 chunk 截断语义说明。

### 可以保留（合理的教学化）
- 参数量/层数/宽度缩小
- 合成数据替代 LeRobot 真实读取
- tokenizer 替代
- Muon 简化实现
- 单机 CPU 训练

---

## 9. 逐项自查：是否只「shape 对」而「语义错」

| 检查项 | 结果 |
|---|---|
| 模块功能一致 | v1 除 P1/P2 外一致；v2 除 P3 外一致 |
| 计算过程一致 | flow matching、掩码、RoPE 公式逐字一致；ViT 内部不同 |
| 数据语义一致 | `images` 是 patch 序列而非 RGB（已正确）；joint_mask 空洞语义正确；**但视觉特征尺度被改变（P1）** |
| 信息交互方式一致 | 双流序列拼接口径一致；**但 v2 头数分组方式被改变（P3）** |
| 算法目标一致 | L1 flow matching、masked mean、MoE 辅助损失一致 |

**结论：不能仅凭 shape 对齐判定一致。**存在 P1/P2/P3 三处实质差异，
其中 P1、P3 属于「改变了计算语义」。

---

## 10. 最终结论

> ## **③ 整体架构相似，但核心算法存在差异**

- **骨架级**：✅ 一致。模块划分、连接关系、数据流向、维度契约、flow matching 目标函数、掩码规则、双流融合**全部保留**。
- **计算级**：❌ 存在差异。
  - P1：视觉/语言特征进入融合前的**尺度**被改变（可直接修正）
  - P2：ViT 内部**位置编码与注意力感受野**被简化（可接受但须声明）
  - P3：v2 的**跨模态注意力头分组**被教学版重写（必须修正或降级结论）

**距离「原理一致，只有工程规模缩小」还差**：修正 P1 与 P3，并显式声明 P2。

**距离「核心原理一致，但部分实现存在教学化替代」**：修正 P1 后即可达到，
P2/P4/P5/P6/P7 均可归入「已声明的教学化替代」。

---

## 附：可复查命令

```bash
# P1 证据：训练实际路径无缩放
awk 'NR>=1548 && NR<=1600' vla/lingbot-vla/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py | grep 'sqrt'
# → 空

# P1 对照：PaliGemma 路径有缩放的净效果为 1
grep -n 'hidden_size\*\*0.5' vla/lingbot-vla/lingbotvla/models/vla/pi0/modeling_pi0.py
grep -n 'shape\[-1\] \*\* 0.5' vla/lingbot-vla/lingbotvla/models/vla/pi0/modeling_pi0.py

# P3 证据：cat 要求 head 数相同
sed -n '331,355p' vla/lingbot-vla-v2/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py

# P5 证据：v2 joint_mask 为 3D
sed -n '1291,1298p' vla/lingbot-vla-v2/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py
```


---

## 11. 修复后的复审结论（2026-12-02 更新）

### 11.1 逐项修复状态

| 编号 | 问题 | 状态 | 数值证据 |
|---|---|---|---|
| P1 | 图像/语言 embedding 缩放 | ✅ 已修复 | `embed_prefix` 图像部分与 `vision()` 输出 **max\|diff\| = 0.0** |
| P2 | Vision 缺 2D-RoPE | ✅ 已修复 | patch(0,1) vs patch(1,0) 编码差 **0.1428 ≠ 0**（真 2D） |
| P3 | v2 头数不等仍拼接 | ✅ 已修复 | 配置断言拦截 + 前向梯度范数 10.35 |
| P4 | 推理未用 KV cache | ✅ **新修复** | 与完整前向相对误差 **2.24e-07**；加速 **2.2~2.7x** |
| P5 | v2 joint_mask 2D | ✅ **新修复** | shape `(2,50,55)` 3D；固定种子下差异 **0.00e+00** |
| P6 | tokenizer 替代 | 保留（B 类，已声明） | — |
| P7 | Muon 简化 | 保留（B 类，已声明） | — |
| P8 | action_is_pad 未讲解 | 保留（文档层面） | — |

### 11.2 复审结论

> ## **② 核心原理一致，但部分实现存在教学化替代**

**依据**：

1. **核心算法机制全部有证据支持且实现一致**
   - flow matching（`x_t=ta+(1-t)n`, `u=n-a`）：逐字一致
   - 双流联合注意力（序列维拼接 + 共享注意力）：机制一致
   - GQA（16 q / 2 kv）：一致
   - `make_att_2d_masks` 的 cumsum 规则：逐字复刻
   - `joint_mask` 只算真实维 + 中间带空洞：与上游 `pad_and_concat` 一致
   - Euler 10 步去噪：数学一致
   - Conv3d(2,14,14) → 256 patch → spatial merge → 64 token：一致
   - **推理 KV cache（prefix 只算一次）**：机制一致且数值等价
   - MoE / AdaRMSNorm / woclip（v2）：一致

2. **剩余差异均为已声明的教学化替代（B 类）**
   - tokenizer 字符级替代
   - Muon 简化实现
   - Vision 窗口注意力未复现
   - v2 推理未实现 cache
   - 参数量/层数缩小（A 类）

3. **原有 C 类（改变核心算法原理）项已全部消除**
   - P1（融合尺度）→ 已恢复
   - P2（位置建模）→ 已恢复 2D-RoPE
   - P3（注意力头分组）→ 已改为结构自洽

### 11.3 仍不能宣称的事项（保持严格）

以下**明确不宣称已修复或已一致**：

| 项 | 标注 |
|---|---|
| Qwen3-VL-4B 真实注意力头数 | **证据不足** |
| 上游 v2 是否另有头数对齐机制 | **证据不足** |
| 论文中 MoE/AdaRMSNorm 公式表述 | **证据不足**（未逐页核对 PDF） |
| 上游 flex_cached 注意力数值行为 | **证据不足**（外部 kernel） |
| 预训练阶段训练细节 | **证据不足** |
| Vision 窗口注意力 | **未实现**（B 类简化） |
| v2 推理 KV cache | **未实现**（B 类简化） |

### 11.4 验证执行情况

两版 `regression.py` 覆盖 10 项检查，全部**实际运行通过**：

| 检查 | v1 | v2 |
|---|---|---|
| 语法 / 导入 / 前向 / Shape / 数据流 | ✅ | ✅ |
| 注意力掩码语义 | ✅ | ✅ |
| 梯度传播（按双流/MoE 语义） | ✅ | ✅ |
| 推理流程（cache 等价性） | ✅ | ✅ |
| 资源占用 | 0.71GB | 0.79GB |
| 教学演示功能 | ✅ | ✅ |
| 训练收敛 | 1.05→0.52 | 0.95→0.85 |

### 11.5 验证过程中额外发现的三个「非缺陷」

修复过程中回归测试暴露了 3 个**看起来像 bug、实际符合原版语义**的现象，
均已核实并记录（详见 `FIXES_修改追踪记录.md`）：

1. **末层 VLM 参数无梯度** —— 原版 loss 只经 expert 路径反传，
   `outputs_embeds[0]` 不进入主 loss（`modeling_lingbot_vla.py:1714,1732`）。
   3 层模型实测：layer0/1 全有梯度，仅 layer2 输出侧缺失。
2. **MoE 专家梯度为 0** —— top-k 路由的正常稀疏性。
3. **float32 精度导致等价性误判** —— 差异 `1.19e-07` 恰为 float32 eps，
   判据必须用相对误差并参考 dtype 精度。
