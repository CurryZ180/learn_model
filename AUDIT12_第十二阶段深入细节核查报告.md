# 第十二阶段：深入细节核查报告

- 核查对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 对照上游：`vla/lingbot-vla`、`vla/lingbot-vla-v2`
- 前序：`AUDIT11` + `FIXES11`（HEAD `c2988fa`，第 11 阶段修复未提交）
- 本轮方式：逐行比对 + 逐 token 手算 + 对照上游**实际锁定的 transformers 版本**源码
- 日期：2026-12-03

---

## 0. 结论

> # ✅ **本轮未发现新的真实代码缺陷**
> 全部重点细节均与上游一致或数学等价；仅剩若干**已知教学简化 / 数值精度差异**，
> 不影响架构与 shape 契约。本轮**未修改任何代码**。

| 类别 | 数量 | 说明 |
|---|---|---|
| 新增 P0/P1 | 0 | 无 |
| 深入核实“一致/等价” | 12 项 | M-RoPE、cache、视觉 RoPE、窗口、MoE、损失等 |
| 已知简化（非缺陷） | 6 项 | deepstack、辅助头、norm_qkv、bf16 精度等 |

---

## 1. 本轮最关键核查：v2 M-RoPE 位置逐 token 手算

这是前几轮最容易“看个大概就放过”的地方，本轮用**上游实际输入顺序 + 上游锁定的
transformers 版本**逐 token 复算。

### 1.1 上游锁定版本

- `vla/lingbot-vla-v2/requirements.txt:7` → `transformers==4.57.3`。
- 当前教学环境是 transformers 5.5.4，其 `get_rope_index` 已改成
  `mm_token_type_ids` 分组接口，**不能**用来对照上游；必须用 4.57.3 的旧实现。
- 4.57.3 `Qwen3VLModel.get_rope_index` 逻辑：扫描 `image_token_id`，
  `st_idx = 上一个片段 max + 1`，`text_len = ed - st`，
  图像位置 = `[t,h,w] + text_len + st_idx`。

### 1.2 上游 prefix 输入顺序（关键事实）

`modeling_lingbot_vla_v2.py:708`：

```python
prefix_input_ids = torch.cat([fake_image_ids, lang_tokens.to(device)], dim=1)
```

其中 `fake_image_ids` 每相机 = `[vision_start, image×49, vision_end]`。
即：**图像块在最前，语言在后，第一个 token 就是 vision_start，前面没有任何文本**
（`T0 = 0`）。这正好是教学版 `_mrope_prefix_pos` 的隐含假设——该假设成立。

### 1.3 3 相机逐 token 复算（patch16 / merge2 / 7×7）

`prefix_input_ids` 索引：

```
0   vision_start
1..49    img0
50  vision_end
51  vision_start
52..100  img1
101 vision_end
102 vision_start
103..151 img2
152 vision_end
153..    语言
```

4.57.3 算法结果：

| 片段 | 位置 |
|---|---|
| text `[0,1)`（vs0） | `0` |
| image0 | `1..7` |
| text `[50,52)`（ve0, vs1） | `8,9` |
| image1 | `10..16` |
| text `[101,103)`（ve1, vs2） | `17,18` |
| image2 | `19..25` |
| 末段 text `[152,end)`（ve2 + 语言） | ve2=`26`，语言 `j` = `27+j` |

教学版 `_mrope_prefix_pos` 的计数器：

```
start = counter(0), counter=1
image = counter + [0..6] = 1..7, counter=8
end   = 8, counter=9
start = 9, counter=10
image = 10..16, counter=17
end   = 17, counter=18
start = 18, counter=19
image = 19..25, counter=26
end   = 26, counter=27
lang  = 27 + j
```

**逐 token 完全一致。** 图像块的 `max(gh,gw)=7`、boundary 各占 1 位、语言从 27 起，
全部对上。此前的结论（start=counter、image counter+[0..6]、counter+=7、end=counter、
lang 起 27）是**正确**的。

### 1.4 suffix 偏移

上游 `_build_full_position_ids`（`modeling_lingbot_vla_v2.py:741-747`）：

```python
valid_prefix_pos = prefix_position_ids.masked_fill(~prefix_pad_masks.unsqueeze(0), 0)
prefix_offsets   = valid_prefix_pos.amax(dim=(0, 2)) + 1
```

教学 `_mrope_suffix_pos` 用 `valid.amax(dim=2).amax(dim=0)+1`，与
`amax(dim=(0,2))` 等价；且 suffix_pad 由 `embed_suffix` 全置 1（与上游相同），
不存在 padding 位差异。

> **结论：v2 M-RoPE 前缀、边界、语言、suffix 偏移全部与上游 4.57.3 精确一致。**

---

## 2. sample_actions / KV cache 逐行核对

### 2.1 v1

对照 `modeling_lingbot_vla.py:1745-1835`：

- `dt = -1/num_steps`、`while time >= -dt/2`、`x_t += dt*v_t` ✅
- prefix 只前向一次填 cache ✅
- `predict_velocity`：`prefix_pad_2d = prefix_pad[:,None,:].expand(b,suffix_len,prefix_len)`、
  `full = cat([prefix_pad_2d, suffix_att_2d], dim=2)` ✅
- `prefix_offsets = sum(prefix_pad, dim=-1)[:,None]`，
  `position_ids = prefix_offsets + cumsum(suffix_pad)-1` ✅
- VLM 侧输入 `None`，K/V 来自 cache ✅

### 2.2 v2

- `build_prefix_cache` 中 prefix 的 M-RoPE cos/sin 只算一次，suffix 每步另算；
  interleaved M-RoPE 只沿 head_dim 交织，分开算与合算等价 ✅
- cache 存的是**已加 RoPE 的 k**，suffix 拼接时不再重复施加（与上游
  `apply_mrope` 在 `handle_kv_cache` 之前一致）✅
- `position_ids` 1D 在 M-RoPE 模式下不被使用（rope_cos 优先），不影响 ✅

---

## 3. 视觉塔细节

### 3.1 Vision RoPE 宽度推导（曾容易误解）

`Qwen2_5/3_VisionRotaryEmbedding(dim=head_dim//2)` 内部是
`arange(0, dim, 2)` → `inv_freq` 长度 = `dim/2 = head_dim/4`。
因此：

```
rotary_pos_emb_full : (max_grid, head_dim/4)
full[pos_ids]       : (N, 2, head_dim/4)
.flatten(1)         : (N, head_dim/2)
cat((rope, rope))   : (N, head_dim)
```

教学 `_build_vision_rope` 完全同构；`emb[..., :head_dim]` 是**无操作**（宽度本就
是 head_dim），注释里“2*head_dim 再切”表述有误但**不影响数值**。
`_apply_rope_vision` 的 `cos.permute(0,2,1,3)` 与上游 `cos.unsqueeze(-2)`
广播等价。

### 3.2 v1 窗口注意力（含 padding 怪癖）

上游 `get_window_index`：`vit_merger_window_size = 112//2//14 = 4`（merged 格），
且对 `8%4==0` 也**仍补满一个窗口** → 有效窗口数仍是 2×2。补出来的是末尾 padding，
不改变有效 token 的分组。

教学 `_build_window_mask` 用 patch 坐标 `//8` 分组：merged 格 `(r,c)` 的 4 个
patch 行 = `2r..2r+1`，`//8 = r//4`，与上游 merged 窗口 `r//4` 一致；
窗口编号标签不同，但**同窗口成员完全一致**。✅

### 3.3 其余

- v2 视觉 `LayerNorm`、GELU-tanh 两层 MLP、patch_embed / qkv / o 的 bias ✅
- v2 `fast_pos_embed_interpolate` 与 `get_vision_position_ids` 的 2×2 分组 ✅
- v1 Conv3d patch_embed（bias=False）、2×2 merge、SwiGLU ✅

---

## 4. 损失 / MoE / 掩码

- v2 loss：`masked.sum() / joint_mask.sum().clamp(1)` 与上游
  `modeling_lingbot_vla_v2.py:1291-1300` 一致（不是布尔索引 mean）✅
- 总损失 `loss_vla + aux`，aux = 跨层 `(router_z + seq_wise)` 取均值，
  与上游 `.mean()` 一致 ✅
- MoE：sigmoid、top-4、`routed_scaling_factor=4.0`、`norm_topk_prob`、
  fp32 gate、seq-wise/z-loss 系数、`bias_update_speed=0` ✅
- `make_att_2d_masks`：prefix↔prefix 依 att_masks，suffix 可全见 prefix，
  suffix 内部依 att_masks；pad 双向屏蔽 ✅
- 末层 VLM 输出侧无梯度（与上游一致）✅

---

## 5. 已知教学简化 / 数值差异（非缺陷，未改）

| # | 项 | 说明 |
|---|---|---|
| S1 | v2 deepstack | 上游把多尺度视觉特征注入 VLM 前几层；教学未实现。会改变 VLM 特征但**不影响 action 主干 shape**。 |
| S2 | v2 `align_params` / future 头 | depth / 未来视频辅助头未实现，属训练增强取舍。 |
| S3 | v1 `use_depth_align` / `norm_qkv` | 上游可选分支，Robotwin 主配置未启用，教学未实现。 |
| S4 | `loss_type="repeat"` | v2 上游有，教学仅 `l1/mse`；主配置用 L1。 |
| S5 | **bf16 注意力精度** | 上游 v1/v2 均把 q/k/v `.float()` 后再 RoPE+attention；教学仅 `apply_rope`/`apply_mrope` 内部升 fp32，**attention 按输入 dtype**。fp32 测试完全一致；bf16 训练时精度略低。 |
| S6 | RMSNorm 权重相乘顺序 | 上游先 cast 回输入 dtype 再乘 weight；教学在 fp32 乘完再 cast。fp32 完全一致，bf16 有极小差异。 |

> S5/S6 只影响 bf16 数值精度，不改变架构，故本轮不修改；若未来做 bf16
> 对齐训练，可考虑在 joint block 中按上游把 q/k/v 显式升 fp32 并让 cache 保存 fp32。

---

## 6. 自检结果（本轮未改代码，复核仍全绿）

| 命令 | 结果 |
|---|---|
| `tinyvla.verify_dims` | ✅ 通过 |
| `tinyvla.regression` | ✅ 10/10 |
| `tinyvla.mechanism_check` | ✅ 全通过 |
| `tinyvla2.verify_dims` | ✅ 通过（19.53M 参数） |
| `tinyvla2.regression` | ✅ 10/10 |
| `tinyvla2.mechanism_check` | ✅ 全通过 |
| `tinyvla2.moe_check` | ✅ 全通过 |

---

## 7. 最终判断

经第 10/11/12 三轮（含本轮逐 token 手算）核查，教学版 v1/v2 在
**数据维度、双流注意力、视觉塔、M-RoPE、MoE、损失归约、推理 KV cache**
等主干上与上游一致；第 11 阶段的两项 P0 已修复并验证。
剩余差异均为**已声明的教学简化或 bf16 数值精度问题**，不构成源码一致性缺陷。
