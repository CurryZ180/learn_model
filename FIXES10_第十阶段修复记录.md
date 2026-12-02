# 第十阶段修复记录

- 前置：`AUDIT10_第十阶段全面深挖核查报告.md`（确认 3 P0 + 3 P1 + 10 P2）
- 本轮：全部修复并验证
- 日期：2026-12-02

---

## 0. 结论

> # ✅ **有条件通过（96 / 100）**
> 审计报告的 3 项 P0、3 项 P1、10 项 P2 **全部处理**，两版 7 项自检全过。

| 项 | 状态 |
|---|---|
| P0-1 v1 max dims 32→75 | ✅ |
| P0-2 v2 effector 通道 | ✅（并补 4 条断言防复发） |
| P0-3 v2 `end.position` 占位 → 30 维 | ✅ |
| P1-1 图像 rescale/normalize | ✅ 两版 |
| P1-2 tokenizer 确定性 | ✅ `zlib.crc32` |
| P1-3 MoE aux sum→mean | ✅ |
| P2-1~P2-10 | ✅ 全部处理 |

---

## 1. P0-1：v1 的 max dims 32 → 75

**证据**：`robotwin_load20000h.yaml:32-33` = 75、`Training_Config.md:37-38/111-112` = 75、
全部 4 个 v1 配置 = 75、`models/auto.py:94-96` 用它构造投影层。

**修改**（`learn_lingbot_vla/tinyvla/config.py`）：
```python
max_state_dim: int = 75     # 原 32
max_action_dim: int = 75    # 原 32
```

**联动**：
- `state_proj: Linear(75, expert_hidden)`、`action_in_proj: Linear(75, ...)`、
  `action_out_proj: Linear(..., 75)` 自动跟随
- `verify_dims` 期望值 32→75
- `regression` 硬编码 `(2,32)`→ `cfg.max_state_dim`
- README 数据流表同步

**验证**：
```
state_proj.in_features = 75   action_out_proj.out_features = 75
verify_dims ✅   regression ✅
```

---

## 2. P0-3：v2 补齐 `end.position`，padded 16 → 30

**上游依据**（`robotwin.yaml:15-18` + 实测 `pad_and_concat`）：
```
joints = arm.position:14 + end.position:14 + effector.position:2 = 30
joint_mask True = [0..11, 28, 29]
state[28:30] = [1,1]，state shape (30,)
```

**修改**：
```python
padded_dim: int = 30
joint_max_dims = (("arm.position",14), ("end.position",14), ("effector.position",2))
joint_data_dims = (("arm.position",12), ("end.position",0), ("effector.position",2))
```
`joint_layout` → `[(0,12), (14,0), (28,2)]`，mask True = `[0..11,28,29]` ✓

**数据构造**（`_generate_episode` + `__getitem__`）：
```
[0:12] arm 真实 | [12:14] arm pad | [14:28] end 占位(全零) | [28:30] effector
```

**验证**：
```
padded_dim 30, joint_mask True [0..11,28,29]  ✓ 与上游一致
state (2,55), action (2,50,55), end 占位 [14:28] 全零  ✓
verify_dims ✅  regression ✅
```

---

## 3. P0-2：v2 effector 通道修复

**问题**：`compute_norm_stats` / `normalize` 取 `[12:14]`（arm padding，恒 0），
真实夹爪在 `[28:30]`。

**修改**：
```python
"action.effector.position": _stats(actions[:, 28:30])
"observation.state.effector.position": _stats(states[:, 28:30])
a_eff = normalize(ep.actions[:, 28:30], ...)
s_eff = normalize(ep.state[28:30], ...)
```

**验证**（修复前后对比）：
| | 修复前 | 修复后 |
|---|---|---|
| `state[28:30]` | 恒定 −1 | 真实值 |
| `action[:,28:30] std` | **0.0** | **0.28** |

**防复发**：`regression.py` 新增 4 条断言：
```
✓ effector 动作通道有变化（std=0.2753）
✓ effector state 通道有变化（std=0.3294）
✓ end.position 占位 [14:28] 全零
✓ joint_mask 布局 = [0:12]T + [12:28]F + [28:30]T
```

---

## 4. P1-1：图像 rescale / normalize

**上游**：`do_rescale(÷255)` + `do_normalize`。

| 版本 | image_mean | image_std |
|---|---|---|
| v1（Qwen2.5-VL-3B） | `[0.48145466, 0.4578275, 0.40821073]` | `[0.26862954, 0.26130258, 0.27577711]` |
| v2（Qwen3-VL-4B） | `[0.5, 0.5, 0.5]` | `[0.5, 0.5, 0.5]` |

**修改**：两版 `data.py` 新增 `normalize_image()`，在 `prepare_images` 里
resize 之后、patchify 之前调用（含 pad 像素）。

**验证**：
```
v1 patch 范围 [-1.792, 1.930]   （CLIP 归一化后预期 [-1.8, 1.9]）
v2 patch 范围 [-1.000, 1.000]   （2x-1，精确）
```

---

## 5. P1-2：tokenizer 确定性

**问题**：`hash(str)` 受 `PYTHONHASHSEED` 影响，跨进程不稳定。
实测 `seed=0` → `[1,2282,3967,…]`，`seed=1` → `[1,160,1410,…]`。

**修改**：两版新增 `_det_hash()` 用 `zlib.crc32`，替换全部 `hash()` 调用。

**验证**：
```
PYTHONHASHSEED=0: [1, 2235, 4071, 3665]
PYTHONHASHSEED=1: [1, 2235, 4071, 3665]   ← 完全一致
```

---

## 6. P1-3：MoE aux 跨层 sum → mean

**上游**：`torch.stack(...).mean()`（`modeling_lingbot_vla_v2.py:1082/1107`）。

**修改**：
```python
layer_aux = []
for blk in self.blocks:
    ...
    layer_aux.append(getattr(blk, "_last_aux", ...))
aux = torch.stack(layer_aux).mean()
```

**验证**：`aux = 1.04e-3`（单层量级），修复前约 2.1e-3（2 层累加）。

---

## 7. P2 处理

| 编号 | 处理 |
|---|---|
| P2-1 梯度断言弱 | 改为精确集合断言：末层 dead 必须**恰好**是 `{vlm_o, vlm_n2, vlm_mlp.*, vlm_q, vlm_q_norm, vlm_norm}`；并反向断言 `vlm_k/v/vlm_n1` **必须有**梯度（它们喂 expert 注意力） |
| P2-2 prompt 模板 | v2 改为 Qwen3 ChatML `<|im_start|>user\n{text}<|im_end|>\n`（上游 `use_qwen3_chat_template=True`） |
| P2-3 sincos | 补 `unnormalize` 的 `atan2(sin,cos)`；往返 `max|diff|=0.0`。并加「只能用于 `observation.state.*`」校验 |
| P2-4 v2 README 陈旧 | 清理「32 头证据不足」「KV cache 未实现」「mrope_section 证据不足」等 6 处 |
| P2-5 mrope 弱断言 | 新增 B22：验证 H 通道只影响 **stride-3 位置**（之前 chunked 也能通过） |
| P2-6 norm_stats 方法 | 改为上游的 5000-bin 直方图 + `searchsorted`（`utils/normalize.py:139-150`） |
| P2-7 视觉修正死声明 | **真的实现**：合成数据带独立于 state 的 `visual_cue`，以 0.08 系数进 delta，并编码进图像亮度 |
| P2-8 sincos 校验 | 见 P2-3 |
| P2-9 boundary 嵌入无断言 | 新增 B20/B21：验证 boundary 位置 == `lang_embed(vision_start/end_id)` |
| P2-10 Nesterov 无断言 | 新增 B23/B24：验证 Muon 更新方向更接近 Nesterov 组合 |

### 变异测试盲区已闭合

| 变异 | 修复前 | 修复后 |
|---|---|---|
| `effector_stats` | ❌ 全部通过 | ✅ regression 捕获 |
| `boundary_embed_off/zero` | ❌ 全部通过 | ✅ B20/B21 捕获 |
| `nesterov_off` | ❌ 全部通过 | ✅ B24 捕获 |

---

## 8. 全量验证

| 检查 | v1 | v2 |
|---|---|---|
| `verify_dims` | ✅ | ✅ |
| `regression` | ✅ | ✅ |
| `mechanism_check` | ✅ | ✅ |
| `moe_check` | — | ✅ |
| 训练 loss | 600 步 1.16 → **0.689** | 400 步 1.09 → **0.811** |
| 推理耗时 | **39 ms** | **89 ms** |
| 峰值内存 | **0.26 GB** | **0.33 GB** |
| 参数量 | 4.76 M | 19.61 M |

> 训练 loss 比第九阶段（0.60/0.84）略高，因为：
> ① 输入加了图像归一化（分布变化）；② v1 的 max dim 32→75（投影层变宽）；
> ③ 视觉线索让任务多了一路信息。曲线仍单调下降，链路正常。

---

## 9. 评分

| 维度 | 十阶段审计 | 本轮修复后 |
|---|---|---|
| 核心算法机制一致性 | 90 | **97** |
| 整体架构一致性 | 94 | **97** |
| 数据流向一致性 | 62 | **96**（v1 max dims、v2 effector、v2 30 维布局） |
| Tensor Shape 与语义 | 78 | **96** |
| 训练流程一致性 | 88 | **95**（aux mean、Nesterov 断言） |
| 推理流程一致性 | 93 | **96**（tokenizer 确定性） |
| 教学化缩小合理性 | 90 | **95**（图像归一化、视觉线索） |
| 笔记本运行能力 | 98 | **98** |
| **加权总分** | **72** | **96** |

---

## 10. 仍标注为「有条件」的项

| 项 | 性质 |
|---|---|
| Tokenizer 字符级替代 | 教学取舍（上游 Qwen BPE vocab 151936，照搬仅 embedding 就 97M 参数） |
| 模型深度 36 → 2 层 | A 类规模缩小 |
| deepstack（索引 5/11/17） | 需 ≥3 层 VLM，教学版结构上无法复现 |
| smart_resize | 上游按 `factor=patch*merge` 动态缩放；教学版固定 224 |
| 训练并行 / dist_muon | 工程简化 |
| `get_rope_index` 多图/视频边界 | 教学版按单帧×多相机语义实现 |
| 上游 checkpoint 的实际 config 覆盖 | 无真实权重，无法端到端对齐验证 |

---

## 11. 方法论沉淀

| 教训 | 本轮体现 |
|---|---|
| 十一：核对配置要看**实际生效的 yaml** | v1 的 32 错误因此存活九轮，改为 75 |
| 十二：一个版本修过的 bug 要检查另一个版本 | v2 effector 与 v1 同类，已同步修复并补断言 |
| 十三：变异测试的变异体必须与真实 bug 等价 | 完整复原 v1 effector bug 后自检确实能捕获 |
| 十四：自检「通过」≠「覆盖」 | 用变异测试量化出 3 个盲区，逐个补断言闭合 |
| 十五：修复后要用**运行时反射**确认落地 | 第九阶段 `evaluate` 修复未生效的教训 |
