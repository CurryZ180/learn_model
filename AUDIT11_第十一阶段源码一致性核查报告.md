# 第十一阶段：源码一致性核查报告

- 核查对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 对照上游：`vla/lingbot-vla`、`vla/lingbot-vla-v2`
- 前序：`AUDIT10` + `FIXES10`（HEAD `c2988fa`）
- 本轮方式：逐文件比对 + 桩/因果自检 + 针对性反例脚本
- 日期：2026-12-03

---

## 0. 结论

> # ⚠️ **第十阶段仍有 2 项未落地的真实代码缺陷**
> 另有一批**文档/自检标签与源码事实不符**（其中一条把 v1 与 v2 的归一化行为写反）。

| 类别 | 数量 | 说明 |
|---|---|---|
| P0（数据流/架构与上游不一致） | 2 | v2 视觉线索断开、v2 最终 expert norm 用错 |
| P1（文档结论与源码相反） | 2 | v1 `bounds_99` 是否 clamp、v2 视觉维度 |
| P2（过期维度/错误注释） | 8 | v1 32→75、v2 16→30 等 |
| 已验证一致 | 若干 | M-RoPE、boundary、30 维布局、MoE、损失、掩码、v1 vision RoPE/窗口 |

本轮已修复 P0/P1 与可安全修正的 P2（详见 `FIXES11_第十一阶段修复记录.md`）。

---

## 1. P0 问题

### 【P0-1】v2 的视觉线索 `visual_cue` 没进图像

**证据（`learn_lingbot_vla_v2/tinyvla2/data.py`）**：

- `_generate_episode()` 让 target 依赖线索：`delta[:4] += 0.08 * visual_cue`；
- `_make_images(state, visual_cue=None)` 支持把线索写进斑块亮度；
- 但 `__getitem__` 缓存图像时调用的是
  `prepare_images(self._make_images(ep.state), cfg)`，**漏传 `ep.visual_cue`**。

v1（`learn_lingbot_vla/tinyvla/data.py`）是正确的：`_make_images(ep.state, ep.visual_cue)`。

**反例脚本结果**：
```
visual_cue = [ 0.624 -0.703 -0.881 -0.371]
used == no-cue : True
used == with-cue: False
cue changes image max|diff| = 0.4406
target delta cue contribution = 0.08*cue
```
即：target 里有一项输入完全观测不到的噪声，`FIXES10 P2-7` 在 v2 实际未接线。

**影响**：模型被迫拟合不可约噪声，loss 下界抬高、学到虚假映射。属数据流断裂。
**修复**：`__getitem__` 传 `ep.visual_cue`（已修）。

### 【P0-2】v2 最终 expert norm 与上游 `final_norm_adanorm=False` 不一致

**上游事实**：
- `configuration_lingbot_vla.py:40` 默认 `final_norm_adanorm=False`；
- `robotwin.yaml` 未覆盖该值；
- `replace_lnorm_with_adanorm(..., final_norm_adanorm)` 在 `False` 时**只替换
  `Qwen2RMSNorm`**；expert 最终 norm 是 `FixQwen2RMSNorm`
  （`qwen2_action_expert.py:492`），**保持不变、不带 time cond**；
- 前向 `models[1].norm(hidden_states)` 单参数调用（`modeling_lingbot_vla.py:577-580`）。

**教学版（修复前）**：只要 `adanorm_time=True` 就用
`exp_norm = AdaRMSNorm(...)`，并传入 `time_emb`。
虽然 zero-init 时数值等价，但会多出 `gamma/beta` 参数、训练后行为不同、
且与上游权重结构不兼容。

**修复**：新增 `final_norm_adanorm: bool = False`；仅当
`adanorm_time and final_norm_adanorm` 时用 `AdaRMSNorm`，否则用普通 `RMSNorm`，
且前向按 flag 决定是否传 `time_emb`（已修）。

---

## 2. P1 问题：文档结论与源码相反

### 【P1-1】“v1 的 `bounds_99` clamp ±1.5” 是错的

- v1 `lingbotvla/data/vla_data/transform.py:50-53`：`bounds_99` 归一化后**直接返回，无 clamp**；
- v2 `transform.py:89-93`：`bounds_99` **才** `clamp(-1.5, 1.5)`；
- v2 `bounds_99_woclip`（98-101）不裁剪。

v2 README、`config.py`、`data.py`、`verify_dims.py` 多处写成“v1 裁剪”，已全部改正；
教学版**代码**本身没问题（v1 Normalizer 不裁剪、v2 NormalizerV2 的 `bounds_99` 裁剪）。

### 【P1-2】v2 的视觉维度仍沿用 v1 的 Qwen2.5-VL 数值

v2 README §1 写 `patch 14 / 1176 / 每相机 64 token / prefix 264 / 总长 315`，
这是 v1（Qwen2.5-VL）的数；v2 实际为
`patch 16 / 1536 / 每相机 49(+2 boundary) / prefix 225 / 总长 276`。已改正。

---

## 3. P2 问题（维度/注释过期）

| # | 位置 | 原内容 | 实际 |
|---|---|---|---|
| P2-1 | v2 README §2 | `padded_dim=16`、effector `[14:16]`、mask `F×39` | `30`、`[28:30]`、`F×25` |
| P2-2 | v2 README §3.1 | `vlm_num_heads=16` 与 32 并存 | 二者必须都为 32 |
| P2-3 | v2 README §0 | v1 max dims `32` | `75` |
| P2-4 | v2 `config.py` joint_layout | `[(0,12),(14,2)]` | `[(0,12),(14,0),(28,2)]` |
| P2-5 | v2 `data.py` docstring | max dims `55（v1 是 32）` | `v1 是 75` |
| P2-6 | v2 `verify_dims.py` | `v1 是 32` / `bounds_99(clamp)` | `v1 是 75` / v1 不裁剪 |
| P2-7 | v1 README | 若干 `(B,50,32)`、`14/32`、padding `14~31` | `(B,50,75)`、`14/75`、`14~74` |
| P2-8 | v1 `config.py` | `proj_width` 返回字符串 `"expert_hidden"` | 返回 `expert_hidden` 数值；v1 README 表格中的旧维度 |

另：`AdaRMSNorm` docstring 写 “gamma.bias=1”，而上游注释与代码不符（代码全部
zero-init），已更正说明。

---

## 4. 已核实“确实一致”的关键点

- **v1 数据维度**：`max_state/action_dim=75`、`padded_dim=16`、`joint_mask` `[0:12]∪[14:16]`。
- **v2 30 维布局**：`arm(12+2pad) | end 占位(14) | effector(2)`，mask `[0:12]∪[28:30]`。
- **v2 vision boundary**：每相机 `49+2=51`，3 相机 153 + 语言 72 = prefix 225。
- **v2 M-RoPE**：start/end 与 image h/w 计数与 `get_rope_index` 一致；`amax` 组合等价；
  `mrope_section=(6,5,5)` 之和 = head_dim/2。
- **v2 MoE**：sigmoid、top-4、`routed_scaling_factor=4.0`、`norm_topk_prob`、
  seq-wise/z-loss 系数、`bias_update_speed=0`、fp32 gate、aux 跨层取均值。
- **v2 flow matching**：`x_t=t·noise+(1-t)·a`、`u=noise-a`、L1，与 v1/v2 上游一致。
- **v1 vision**：2D RoPE（`cat(rope,rope)[..., :head_dim]` 等价）、8×8 patch 窗口、
  SwiGLU、2×2 merge 顺序、`max_wavelength=10000`。
- **双流掩码/梯度**：prefix 不可见 suffix；action 可见 prefix+state；末层 VLM 输出侧无梯度。

---

## 5. 本轮未涉及的教学简化（非缺陷）

- v2 上游 `align_params`（depth/未来视频辅助头）、`use_future_image`、`enable_fp32`
  等训练增强未实现——属教学规模取舍，不影响 action 主干一致性；
- Muon 为简化实现（含 Nesterov / 近似正交化），已在 README 注明。

---

## 6. 自检结果（修复后）

| 命令 | 结果 |
|---|---|
| `tinyvla.verify_dims` | ✅ 通过 |
| `tinyvla.regression` | ✅ 10/10 |
| `tinyvla.mechanism_check` | ✅ 全通过 |
| `tinyvla2.verify_dims` | ✅ 通过（19.53M 参数） |
| `tinyvla2.regression` | ✅ 10/10 |
| `tinyvla2.mechanism_check` | ✅ 全通过 |
| `tinyvla2.moe_check` | ✅ 全通过 |
