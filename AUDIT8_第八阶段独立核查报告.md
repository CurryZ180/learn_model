# 第八阶段：独立核查报告（本轮不修改代码）

- 核查对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 前序自评：第七阶段 99 分
- 本轮要求：**全面核查，先不修改**
- 核查方式：3 个独立审计员分头只读审计 + 主审逐项复核
- 日期：2026-12-02

---

## 0. 核查结论

> # ❌ **第七阶段的 99 分不成立**
> # 本轮独立核查确认 **13 项问题**，其中 **4 项为实质缺陷**
>
> 修正后评分：**v1 ≈ 84 分，v2 ≈ 83 分**（综合 **83 / 100**）

**本轮未修改任何代码。** `git status` 已确认为 clean，
三个审计员的临时探针目录已清理。

### 为什么上一轮会高估到 99

第七阶段的自评把「维度/公式/结构对照通过」当成了全部，
但**没有检查**：训练超参是否忠实、数据管线的语义是否自洽、
配置预设是否与声明用途相符、自检脚本是否存在弱断言。
本轮独立审计恰好从这些「非形状」维度发现了问题。

---

## 1. 实质缺陷（必须修复）

### 【v1-A】effector 数据通道被完全丢弃（数据流真实断裂）

**位置**：`learn_lingbot_vla/tinyvla/data.py:104,106,382,388`

合成数据的 16 维拼接布局是：
```
[0:12]  arm 真实数据
[12:14] arm padding（恒为 0）
[14:16] effector 真实数据（夹爪，[0,1]）
```

但 `compute_norm_stats` 与 `__getitem__` 都从 `[:, 12:14]` 取 effector：

```python
# data.py:104  统计量取自全零的 arm padding 列
"action.effector.position": _stats(actions[:, 12:14]),
# data.py:106
"observation.state.effector.position": _stats(states[:, 12:14]),

# data.py:382  用上面的统计量归一化 pad 列，再拼到 [14:16]
a_eff = self.normalizer.normalize(ep.actions[:, 12:14], "action.effector.position")
```

**实测证据**（我独立执行）：
```
episode state[14:16] 真实夹爪: [0.20391324 0.6250647]
episode state[12:14] arm pad: [0. 0.]
norm_stats effector q01 (来自[12:14]全零): [0.0, 0.0]
最终 state[14:16]: [-1.0, -1.0]          ← 恒定常数
最终 action[14:16] 前2步: [[-1.0,-1.0], [-1.0,-1.0]]
joint_mask True 索引: [0..11, 14, 15]     ← 恰好点亮这两维
```

**后果**：
- 真实夹爪值 `[0.204, 0.625]` 被丢弃，模型看到的夹爪通道是常数 −1
- `data.py:327` 精心写的 `delta[14:16] = 0.3*(1-state[14:16])` 夹爪动力学是**死逻辑**
- 而 `joint_mask` 又把这两维标为真实维、计入 loss → 模型在拟合常数目标

**上游依据**：`lingbotvla/data/vla_data/utils.py:317-344` 的 `pad_and_concat`
按 joints 顺序拼接，effector 实际占 `[14:16]`；统计量应在**原始未 pad 空间**计算。

---

### 【v2-A】缺失 Qwen3-VL 特有的 q_norm / k_norm

**位置**：`learn_lingbot_vla_v2/tinyvla2/model.py`（`JointBlockV2`，全文无 q_norm/k_norm）

**上游依据**（三处互证）：
```python
# transformers v4.57.3 modeling_qwen3_vl.py:410-413
self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # only on head dim
self.k_norm = Qwen3VLTextRMSNorm(self.num_key_value_heads * ..., eps=...)
# :428-429
query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
key_states   = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)

# 仓库内 vla/lingbot-vla-v2/.../qwen3vl_in_vla.py:185-186
query_state = self.self_attn.q_norm(self.self_attn.q_proj(hidden_states).view(hidden_shape))
key_state   = self.self_attn.k_norm(self.self_attn.k_proj(hidden_states).view(hidden_shape))
```

**实测**：`hasattr(block,'vlm_q_norm') == False`

**性质**：这是 Qwen3-VL **相对 Qwen2.5-VL 的架构新增**（对 head_dim 做 RMSNorm 后再施加 RoPE），
属**机制缺失**，不是规模缩小。每层缺 2 组 RMSNorm 参数。
Qwen2.5-VL（v1）没有此设计，所以 v1 不受影响——这正是「跨代差异」，与上轮教训一致。

---

### 【v2-B】prefix 长度漏算 vision boundary tokens（225 而非 219）

**上游依据**：
```python
# configuration_lingbot_vla.py:191  LingbotVLAV2Config 默认开启
kwargs.setdefault("qwen3vl_use_vision_boundaries", True)

# modeling_lingbot_vla_v2.py:543-562
if getattr(self.config, "qwen3vl_use_vision_boundaries", True):
    img_chunks = torch.cat([start_emb, img_emb, end_emb], dim=2)   # 每图前后各 1 个
    image_token_len = num_patch + 2
```
robotwin yaml **未覆盖**该配置 → 默认 True 生效。

**正确维度**：
```
每相机 token = 49 + 2（start/end）= 51
3 相机       = 153
prefix       = 153 + 72 = 225
total        = 225 + 51 = 276
```

**教学版实际**：219 / 270（少了 6 个边界 token）

> 这是我第七阶段报告里的**实质错误**：当时按 3×49+72=219 计算并写入验收目标。
> v1 没有 boundary token（已核对 `modeling_lingbot_vla.py` 的 embed_prefix 无此逻辑），
> 所以 **v1 的 264/315 仍然正确**，只有 v2 错了。

---

### 【v2-C】PatchMerger 的 LayerNorm 维度错误

**上游依据**（`modeling_qwen3_vl.py:93-107`）：
```python
self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size)
#                                                              ^^^^^^^^^^^^^^^^^^^ = 1024（单 patch）
# 主 merger 实例化时传 use_postshuffle_norm=False（:585-587）
def forward(self, x):
    x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
```

即上游主 merger 是：**先对每个 patch token（hidden=1024）做 LayerNorm，
再 view 成 4×hidden 送 MLP**。

**教学版**（`model.py:377,455`）：
```python
self.merge_norm = nn.LayerNorm(h * m * m, eps=1e-6)     # = 512，拼接后维度
...
x = x.view(n_img, (side//m)**2, m*m*cfg.vision_hidden)  # 先拼接
x = self.merge_norm(x)                                   # 再 norm 512 维
```

**实测影响**：输出 `max|diff| = 0.093`，而输出自身 std 仅 `0.197`
→ 差异达输出量级的 **47%**，语义差异显著。

> 注意：教学版的做法相当于上游的 `use_postshuffle_norm=True` 分支，
> 而主 merger 用的是 `False` 分支。两者不可混用。

---

## 2. 配置与声明问题

### 【P4】`MATCH_DIMS`（v1）与 `MATCH_DIMS_V2`（v2）预设失真

这两个预设的**声明用途**是「与上游 checkpoint 完全相同的宽度/深度，只用于核对 shape」
（`config.py:10-11`）。实测：

| 预设 | 项 | 实际值 | 应为 | 来源 |
|---|---|---|---|---|
| v1 `match_dims` | `head_dim` | **16** | **128** | 2048/16 |
| v2 `match_dims` | `vlm_ffn` | **11008** | **9728** | Qwen3-VL-4B text_config |
| v2 `match_dims` | `vision_hidden` | **1280** | **1024** | Qwen3-VL-4B vision_config |
| v2 `match_dims` | `expert_ffn` | **688**（继承 tiny） | **2752** | configuration:77 |
| v2 `match_dims` | `vlm_head_dim` | **32**（继承 tiny） | **128** | config.json |

**v1 实测**：`match_dims: hidden 2048 heads 16 head_dim 16 → num_heads*head_dim=256（应 2048）`

`verify_dims.py` 的 `--check-upstream` 路径从不构造 `match_dims` 预设，
所以 7 轮自检全程没有覆盖到它。

---

### 【P5】注释残留（"改了一半"）—— 本轮特别关注项

v2 上一轮大改后，多处注释仍写旧维度，会严重误导教学读者：

| 文件:行 | 残留注释 | 实际 |
|---|---|---|
| `config.py:209` | `3*2*14*14 = 1176，与 v1 相同` | `3*2*16*16 = 1536` |
| `config.py:136-140` | 「证据不足，需 transformers 4.57.3」「保留 16:24:24 比例」 | 已在 141-153 行确认 [24,20,20] |
| `data.py:30` | `224/patch14/merge2 → 64 token/相机` | patch16 → 49 |
| `data.py:156,190` | `(256,1176)` | `(196,1536)` |
| `model.py:14` | 「v2 显式区分 vlm_num_heads=16 与 action=32」 | 两者都是 32 |
| `model.py:574` | 「VLM 流：16 头 → 投影到 32 头空间」 | 同头数直接拼接 |
| `model.py:716` | `(b,3,256,1176) → (b,264,H)` | `(196,1536) → (219,H)` |
| `model.py:158` | `for dim, offset in ((1,1),(2,2))` | 应为 `enumerate((1,2),start=1)` |

**v1 也有**：`config.py:69-74` 的 P17 注释仍写「VLM 无扩张 / head_dim = hidden//num_heads」，
这在 v1 语境下正确，但未说明 v2 不适用，容易跨代误读。

---

### 【P6】`mrope_interleaved` 是死配置

`config.py:152` 声明 `mrope_interleaved: bool = True`，但**无任何代码读取**；
`MRotaryEmbedding.forward` 无条件执行 interleaved 分支。
行为正确，但配置项无效——若有人设成 False 期望切换，会静默失败。

---

## 3. 训练管线偏差

### 【T1】v2 LR scheduler 只覆盖 Muon 组，AdamW 组不衰减

**位置**：`train.py:216,243-247`
```python
opts, opt_list = build_optimizer(...)
scheduler = LambdaLR(opt_list[0], ...)      # ← 只包了 opt_list[0]（Muon）
for o in opt_list: o.step()
scheduler.step()
```

**上游**（`optim/optimizer.py:203-208`）：`CombinedOptimizer.param_groups`
汇总所有内层组的 groups，调度器覆盖全部参数。

**后果**：所有 1D 参数（norm weight、bias）的 lr 恒为 1e-4，不随 cosine 衰减到 5e-5。

### 【T2】v2 `build_optimizer` 重复构造两套 optimizer

```python
return [
    Muon(matrix, lr=lr),
    AdamW(vector, lr=lr, weight_decay=0.01),
], [Muon(matrix, lr=lr), AdamW(vector, lr=lr, weight_decay=0.01)]   # ← 又建一遍
```
`opts` 从未被使用，白白多分配一份 momentum buffer（浪费内存），
且两个返回值不一致的写法极易被误用。

### 【T3】v2 Muon 缺 Nesterov 动量

**教学版**（`train.py:76`）：`buf.mul_(mom).add_(g)`，然后直接正交化。
**上游**（`optim/muon.py:380-384`）：`buf.lerp_(grad, 1-momentum)`，`update = grad.lerp(buf, momentum)`
（`muon_nesterov=True` 为默认，`robotwin_dist_muon.yaml:71` 显式开启）。

### 【T4】v2 weight_decay 与上游不符

教学版 `0.01`；上游 `arguments.py:270-272` 默认 **0**，robotwin yaml 未覆盖。

### 【T5】v1 训练超参未对齐上游

| 项 | 上游 | 教学版 |
|---|---|---|
| lr | `1.0e-4`（robotwin_load20000h.yaml:34） | 1e-3 |
| vit 分组 | `get_param_groups` **定义了但从未被调用** | 按 `vision.` 前缀分组、lr×0.5 |
| warmup | `lr_warmup_ratio` 默认 0 | 5% 线性 warmup |
| lr 调度 | constant | constant |

> 上游 `train_lingbotvla.py:39` 的 `get_param_groups` 是死代码（全仓库无调用点），
> `build_optimizer` 直接对所有参数用同一 lr。教学版做了上游没做的事。
> 这可以解释为「为 CPU 收敛的教学调整」，但源码注释声明「对应上游」则不准确。

### 【T6】v2 序列级均衡损失公式与上游不同

**教学版**（`model.py:324-330`）：batch-global 统计各专家计数，算 `(frac*E-1)²` 的均值。
**上游**（`modeling_lingbot_vla_v2.py:1084-1107` → `triton_sequence_wise_balance_loss`）：
默认 `sequence_wise_mode="per_sequence"`，按**每条序列**内 top-k 计数 × sigmoid 概率均值，
DeepSeek-V3 形式 `f_i · P_i`。

审计员实测同一组 logits 下两者比值为 **0.022**（差约 45 倍），
既非同一数值也非同一梯度语义。

---

## 4. 自检脚本的弱断言（虚假安全感）

这三个问题解释了「为什么 7 轮自检都说通过，却仍有上述缺陷」。

| 脚本 | 问题 |
|---|---|
| `v2 verify_dims.py:185-197` | 归一化章节**只 print 不 check**。clamp 实现被破坏也会显示 ✅ |
| `v2 regression.py:158-168` | KV cache 检查只验证「两次相同输入输出一致」，**没有** `use_cache=True` vs 完整前向的数值对照（v1 有） |
| `v2 moe_check.py:106` | `ratio = (out - out).abs().mean()` 恒为 0 的死代码占位 |
| `v1 verify_dims.py` | `--check-upstream` 从不构造 `match_dims`，导致 P4 从未被发现 |

---

## 5. 已核查确认无误的项

以下均经**独立执行验证**（细节见各审计员报告）：

### v1
| 项 | 结论 |
|---|---|
| patch 排列 2×2 分组 | ✅ 与 Qwen2VLImageProcessor 数值一致（4×4 toy 逐元素） |
| Vision Conv3d bias=False / SwiGLU bias=True / 2.672× | ✅ 实测全部正确 |
| Vision 2D-RoPE、窗口注意力（4 窗×64 patch） | ✅ 与上游 `get_window_index` 数学等价 |
| 1D RoPE、sinusoidal、sample_beta、make_att_2d_masks | ✅ 与上游 max diff = 0.0 |
| attention bias（qkv True/o False）、GQA、双流拼接 | ✅ |
| joint_mask 掩码语义、loss 布尔索引归约 | ✅ 与 `:1427-1435` 一致 |
| KV cache position_ids / 数值等价 | ✅ |
| Euler 积分、flow matching 数学 | ✅ |
| Normalizer bounds_99（**不 clamp**） | ✅ 与上游一致；v2 文档说"v1 clamp ±1.5"是**错的** |

### v2
| 项 | 结论 |
|---|---|
| patch_size=16 / 196 / 49 / 1536 | ✅ 与 evidence config 一致 |
| 学习式 pos_embed 双线性插值 | ✅ 与 HF `fast_pos_embed_interpolate` max diff = 0 |
| M-RoPE（theta 5e6、interleaved、[6,5,5]、单通道） | ✅ 与 HF 公式逐位一致 |
| Vision LayerNorm / GELU-tanh MLP / Conv3d bias=True | ✅ |
| SwiGLU（VLM + MoE 专家 + 共享专家） | ✅ |
| AdaRMSNorm `(1+γ)x+β`、零初始化 | ✅ 与 `:212-240` 逐字一致 |
| MoE 路由（fp32 gate / sigmoid / top4 / norm / ×4.0） | ✅ 与 `qwen2_action_expert.py:278-301` 一致 |
| vlm_causal 掩码、双流因果方向 | ✅ |
| 数据维度（除 boundary token）、joint_mask 3D | ✅ |
| KV cache 数值等价 9.54e-07 | ✅ |
| flow matching / loss 归约 | ✅ |

---

## 6. 评分修正

| 维度 | 第七阶段自评 | 本轮独立 | 依据 |
|---|---|---|---|
| 核心算法机制一致性 | 100 | **88** | v2 缺 q_norm/k_norm（-6）；seq-wise loss 公式（-2）；merger LN 维度（-4） |
| 整体架构一致性 | 100 | **90** | 其余结构均正确 |
| 数据流向一致性 | 100 | **72** | v1 effector 通道断裂（-15）；v2 boundary token（-13） |
| Tensor Shape 与语义 | 100 | **90** | tiny 预设正确；match_dims 失真 |
| 训练流程一致性 | 96 | **78** | scheduler 覆盖不全、Nesterov、wd、v1 超参 |
| 推理流程一致性 | 100 | **97** | KV cache 正确，仅回归缺强断言 |
| 教学化缩小合理性 | 100 | **92** | 比例本身正确 |
| 笔记本运行能力 | 98 | **98** | 未变 |
| **加权总分** | **99** | **≈83** | |

- **v1：≈84 / 100**（effector 断裂 + MATCH_DIMS + 评估口径）
- **v2：≈83 / 100**（q_norm/k_norm + boundary token + merger LN + 训练三项）

**结论：有条件通过，但需修复 4 项实质缺陷后才能恢复 90+。**

---

## 7. 为什么本轮能发现上轮没发现的问题

| 轮次 | 主要手段 | 盲区 |
|---|---|---|
| 三 | 桩替换 | 只查"是否执行"，不查"是否忠实" |
| 五 | 模块结构对照 | 只看模块类型，不看数据语义 |
| 六 | 源码级数值对比 | 只比函数，不比管线 |
| 七 | 拿真实 config | **只比配置数值，不比训练管线和数据自洽性** |
| **八** | **多审计员 + 非形状维度** | — |

第七阶段把所有精力放在「维度/公式/结构」上，而这三类都通过了。
本轮转向四个新维度后立刻发现问题：

1. **数据管线自洽性**：合成数据的布局与统计量取的列是否一致（→ v1 effector 断裂）
2. **配置声明与实现的相符性**：`match_dims` 是否真能用于其声明的用途（→ P4）
3. **训练超参与配置文件的逐项对照**（→ T1–T5）
4. **自检脚本本身的断言强度**（→ 第 4 节）

> **教训八**：「维度对了」≠「数据语义对了」；
> 「自检通过」≠「自检有效」。

---

## 8. 建议的修复优先级（本轮不执行）

| 优先级 | 项 | 理由 |
|---|---|---|
| P0 | v1 effector 通道 | 数据流真实断裂，模型在学常数 |
| P0 | v2 q_norm / k_norm | 架构机制缺失 |
| P0 | v2 boundary tokens（225/276） | 数据维度与上游不符 |
| P1 | v2 merger LayerNorm 维度 | 47% 输出差异 |
| P1 | v2 scheduler 覆盖全组 + 去掉重复 optimizer | 训练正确性 |
| P2 | MATCH_DIMS 修正 | 声明用途失效 |
| P2 | v2 seq-wise loss 公式 | 辅助损失语义 |
| P3 | 注释清理、死配置、自检弱断言 | 可维护性 |
