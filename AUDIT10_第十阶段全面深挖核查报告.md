# 第十阶段：全面深挖核查报告（本轮不修改代码）

- 核查对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 前序：第九阶段自评 95 分
- 本轮方式：**4 个独立审计员分头深挖 + 主审逐项复核**，只读、不改代码
- 日期：2026-12-02

---

## 0. 结论

> # ❌ **95 分不成立。本轮确认 3 项 P0 + 3 项 P1 + 6 项 P2**
> 其中 **v1 的 `max_state_dim/max_action_dim` 用错（32 vs 上游 75）**
> 是**九轮审计从未发现的重大维度错误**。

**本轮未修改任何项目文件**（`git status` 已确认）。

| 类别 | 数量 | 说明 |
|---|---|---|
| P0（数据维度/数据流断裂） | 3 | 直接违反「数据维度必须一样」 |
| P1（机制/可复现性） | 3 | 影响忠实度或训练/推理正确性 |
| P2（自检/文档/边界） | 6 | 影响可维护性与防回归能力 |

---

## 1. P0 问题

### 【P0-1】v1 的 `max_state_dim` / `max_action_dim` 用错：32 vs 上游 **75**

这是**九轮审计全部漏检**的问题。

**教学版**（`learn_lingbot_vla/tinyvla/config.py:50-51`）：
```python
max_state_dim: int = 32
max_action_dim: int = 32
```
且 docstring 明确写「`max_state_dim` 默认 32」「`max_action_dim` 默认 32」，
并声明「与上游 `configs/vla/robotwin_load20000h.yaml` 完全相同」。

**上游实际值**：
```yaml
# vla/lingbot-vla/configs/vla/robotwin_load20000h.yaml:32-33
max_action_dim: 75
max_state_dim: 75
```
且 `configs/vla/Training_Config.md:37-38` 与 `:111-112` 两处文档都写 **75**。
全部 4 个 v1 配置（robotwin / robotwin_depth / real / real_depth）都写 75。

**配置如何进入模型**：
```python
# lingbotvla/models/auto.py:94-96
config.max_action_dim = config_kwargs['max_action_dim']   # = 75
config.max_state_dim  = config_kwargs['max_state_dim']    # = 75
```
模型的 `state_proj = Linear(config.max_state_dim, proj_width)`、
`action_out_proj = Linear(proj_width, config.max_action_dim)`
（`modeling_lingbot_vla.py:1472,1475`）——即上游实际是 **75 维**。

**为什么九轮都没发现**：历轮核对的是 `arguments.py:518-525` 的 **argument 默认值 32**，
而 yaml 覆盖成了 75。教学版声明跟随 yaml，却用了 argument 默认值。

**影响**：
- `state` / `actions` 张量宽度：教学版 32，上游 75
- `state_proj` / `action_in_proj` / `action_out_proj` 的输入/输出宽度
- `joint_mask` 长度：32 vs 75
- 直接违反用户第一要求「**数据维度必须一样**」

> 注：v2 的 `max_state_dim=max_action_dim=55` 与上游 robotwin.yaml:63-64 的 **55 一致**，
> 所以这个错误是 **v1 专属**。

---

### 【P0-2】v2 的 effector 通道断裂（v1 第八轮修复未同步）

**与 v1 第八阶段修掉的 bug 完全相同，v2 从未修复。**

**教学版**（`learn_lingbot_vla_v2/tinyvla2/data.py`）：
```python
:138  "action.effector.position": _stats(actions[:, 12:14]),              # ← 恒 0 的 arm pad
:140  "observation.state.effector.position": _stats(states[:, 12:14]),    # ← 恒 0
:321  a_eff = normalize(ep.actions[:, 12:14], "action.effector.position")
:326  s_eff = normalize(ep.state[12:14], "observation.state.effector.position")
```
但同文件 `_generate_episode:282-283` 明确写：
```python
state[12:14] = 0.0                              # arm 的 padding 位
state[14:16] = rng.uniform(0, 1, size=2)        # 真实夹爪
```

**实测证据**（我独立执行）：
```
真实夹爪 state[14:16]:  [0.20391324 0.6250647]
arm pad   state[12:14]: [0. 0.]
norm_stats effector q01: [0.0, 0.0]          ← 取自全零 pad 列
最终 state[14:16]:      [-1.0, -1.0]         ← 恒定常数
最终 state[12:14]:      [0.0, 0.0]
action[:,14:16] std:    0.0                  ← 夹爪通道完全恒定
夹爪[14]是否恒定:        True
joint_mask True 索引:   [0..11, 14, 15]      ← 恰好点亮这两个死通道
```

**后果**：真实夹爪值被丢弃，模型看到的夹爪通道是常数 −1，
而 `joint_mask` 把它计入 loss → 模型在拟合常数。
`data.py:287` 的 `delta[14:16] = 0.3*(1-state[14:16])` 夹爪动力学是死逻辑。

**为什么没被发现**：v2 的自检**完全没有 effector 断言**
（`verify_dims.py:133` 只检查 `joint_mask[14:16]=True`，不检查数值）。
而 v1 在第八阶段加过这条断言（`regression.py:103-112`），v2 没有同步。

---

### 【P0-3】v2 的 padded 布局漏掉 `end.position`：16 维 vs 上游 **30 维**

**上游 v2 robotwin 配置**（`configs/vla/robotwin/robotwin.yaml:15-18`）：
```yaml
joints:
  - arm.position: 14
  - end.position: 14        # ← 教学版没有这一项
  - effector.position: 2
```

**实测上游 `pad_and_concat` 输出**（执行 `lingbotvla/data/vla_data/utils.py`）：
```
joints  ['arm.position', 'end.position', 'effector.position']
maxdims {arm:14, end:14, effector:2}
joint_mask True 索引 [0..11, 28, 29]
state[14:16] = [0,0]   state[28:30] = [1,1]
state shape (30,)      action shape (50, 30)
```
即上游因 `end.position` 在 norm_stats 中不存在（`assets/norm_stats/robotwin.json`
只有 4 个 key，无 end.position），生成 14 维全零占位 + mask False，
**effector 实际落在 `[28:30]`，总长 30**。

**教学版**（`config.py:58-59`）：
```python
joint_max_dims = (("arm.position", 14), ("effector.position", 2))   # 缺 end.position
```
→ `padded_dim=16`，effector 落在 `[14:16]`，mask True 在 `[0..11,14,15]`。

**影响**：
- 同一物理通道的索引不同（`[14:16]` vs `[28:30]`）
- `joint_mask` 位置不同
- 与上游权重/语义不兼容
- 虽然 padded 到 55 后总形状一致，但**内部布局不同**

---

## 2. P1 问题

### 【P1-1】两版都缺失 image_processor 的 rescale / normalize

**上游**：图像先转 uint8，再交给 `image_processor`，它执行
`do_rescale`（÷255）与 `do_normalize`（减均值除标准差）。

| 版本 | 上游 image_mean | 上游 image_std |
|---|---|---|
| v1（Qwen2.5-VL） | `[0.48145466, 0.4578275, 0.40821073]` | `[0.26862954, 0.26130258, 0.27577711]` |
| v2（Qwen3-VL） | `[0.5, 0.5, 0.5]` | `[0.5, 0.5, 0.5]` |

（已从 HuggingFace `preprocessor_config.json` 实测确认）

**教学版**（`data.py::prepare_images`）：
```python
resized = resize_with_pad(img, 224, 224, pad_value)
out.append(to_patch_sequence(resized, cfg))     # ← 直接把 [0,1] 原值送进 Conv3d
```
**完全没有 rescale / normalize**。

**影响**：Conv3d 的输入分布与上游差一个仿射变换
（v1 约 `(x-0.48)/0.27`，v2 约 `2x-1`）。教学版能从零训练，但**不是同分布输入**。

**补充**：教学版 `resize_with_pad` 也缺上游的 `smart_resize`
（按 `factor = patch_size × merge_size` 动态缩放）。

---

### 【P1-2】两版 SimpleTokenizer 用 Python `hash()`，跨进程不确定

**代码**（`v1 data.py:232` / `v2 data.py:227`）：
```python
toks = [self.BOS] + [(hash(c) % (self.vocab_size - 4)) + 2 for c in text[5:]]
```
Python 的 `hash()` 对 str 默认启用 **PYTHONHASHSEED 随机化**。

**实测**（同一句 prompt，不同进程）：
```
PYTHONHASHSEED=0: [1, 2282, 3967, 3316, 779, 3362]
PYTHONHASHSEED=1: [1, 160, 1410, 3455, 652, 2704]
```

**影响**：
- v2 docstring 写「**确定性**字符级分词器」，与事实矛盾
- **训练与推理在不同进程时，同一文本的 token id 完全不同**
- 同一进程内可复现，跨进程不可复现

---

### 【P1-3】v2 MoE 辅助损失跨层 **sum**，上游是跨层 **mean**

**教学版**（`model.py:966`）：
```python
for blk in self.blocks:
    ...
    aux = aux + getattr(blk, "_last_aux", aux)      # ← 累加
```

**上游**（`modeling_lingbot_vla_v2.py:1078-1082` / `:1099-1107`）：
```python
router_z_loss = coeff * torch.stack(router_z_layer_losses).mean()   # ← 取均值
seq_wise_loss = coeff * torch.stack(seqwise_layer_losses).mean()    # ← 取均值
```

**影响**：
- 教学版 2 层 → aux 约为上游应有值的 **2 倍**
- 若改成 `match_dims`（36 层）→ aux 放大 **36 倍**，会把主损失压垮
- 这是「层数缩小后暴露不出」的系统性语义偏差

---

## 3. P2 问题

| 编号 | 问题 | 位置 | 说明 |
|---|---|---|---|
| P2-1 | v2 `regression` 末层 VLM 梯度断言是弱断言 | `regression.py:137-162` | 用 `len(last_vlm_dead)>0` + `vlm_norm` 凑数，未验证「无梯度的集合是否正确」。实测末层 `vlm_q/k/v/n1` 其实**有**梯度，只有 `vlm_o/n2/mlp` 无梯度 |
| P2-2 | v2 prompt 模板用 v1 风格 | `v2 data.py:223-224` | 上游 v2 默认 `use_qwen3_chat_template=True` → Qwen3 ChatML；教学版用 `<bos>...\n`（PaliGemma 风格） |
| P2-3 | 两版 `sincos` 的 `unnormalize` 缺失 atan2 | `v1 data.py` 无 / `v2 data.py:107-124` | 上游 `transform.py:172-183` 用 `atan2(sin,cos)` 还原角度；教学版直接返回原值。当前默认 norm_type 不触发 |
| P2-4 | v2 README 多处陈旧声明与代码矛盾 | `v2 README.md:366-379,458-467,471-488,546` | 仍写「32 头证据不足」（已由 evidence 证实）、「KV cache 未实现」（已实现）、`vlm_head_dim=16`（实为 32）、「mrope_section 证据不足」（已有 [24,20,20]） |
| P2-5 | v2 `mrope` 弱断言无法区分 chunked / interleaved | `mechanism_check.py:258-279` | B11/B12 只断言「H/W 改变产生差异」，若改回 chunked 仍会通过（当前实现经比对是正确的，但脚本防不住回归） |
| P2-6 | 两版 norm_stats 统计方法不同 | `data.py::compute_norm_stats` | 教学版用 `np.quantile` 精确分位数；上游用 5000-bin 直方图 + `searchsorted`。数值有微小差异 |
| P2-7 | 两版注释声明「视觉修正项」但未实现 | `v1 data.py:311` vs `:328-333` | delta 只来自 state，图像斑块也是 state 的确定性函数，视觉与 state 信息冗余，「规律 2」是死声明 |
| P2-8 | v1/v2 `SimpleTokenizer` 的 `sincos` 只允许 state 的校验缺失 | `v2 data.py:96-97` | 上游 `transform.py` 对非 state 键用 sincos 会 raise，教学版不校验 |
| P2-9 | v2 boundary token 只被「数量/形状」覆盖，**embedding 语义无断言** | `verify_dims.py` / `regression.py` / `mechanism_check.py` / `moe_check.py` | 变异测试实证：把 boundary 位置的 embedding 换成相邻 patch 均值（`boundary_embed_off`）或置零（`boundary_embed_zero`），4 个自检**全部通过**（`FAIL_COUNT=0`）。说明脚本只验了「有 6 个 token」，没验「这 6 个是 vision_start/end 的嵌入」 |
| P2-10 | v2 Muon 的 Nesterov 无任何断言覆盖 | `train.py` | 变异测试实证：去掉 Nesterov（`nesterov_off`）后 4 个自检全部通过 |

---

## 4. 已核查确认无误的项

| 项 | 结论 |
|---|---|
| 两版 patch 2×2 分组顺序 | ✅ 与真实 `Qwen2VLImageProcessor` 逐元素一致（p=14 与 p=16 都验过） |
| `resize_with_pad` 几何 | ✅ bilinear + 内容右下 + pad_w,0,pad_h,0，与上游逐行一致 |
| v2 q_norm / k_norm | ✅ 先 view 后 norm，与上游 `:426-429` 一致；数值 `0.00e+00` |
| v2 M-RoPE interleaved | ✅ 与 transformers 4.57.3 `:299-314` 逐字一致；数值 `0.00e+00`；batch 隔离正常 |
| v2 vision（Conv3d bias/ LayerNorm/ gelu_tanh/ merger per-patch LN） | ✅ 与 Qwen3-VL 源码一致 |
| v2 pos_embed 双线性插值 | ✅ 与上游 `fast_pos_embed_interpolate` `max\|diff\|=0.0` |
| v2 AdaRMSNorm（零初始化 + `(1+γ)x+β`） | ✅ 与 `modeling_lingbot_vla.py:212-240` 逐字一致 |
| v2 SwiGLU / MoE 路由（fp32 gate/sigmoid/top4/norm/×4.0） | ✅ 与上游一致 |
| v2 boundary token id 隔离 | ✅ 4094/4095 vs 文本最大 3768，无冲突 |
| v2 KV cache 数值等价 | ✅ `7.15e-07` |
| 两版 flow matching 数学 / Euler 10 步 | ✅ 端点验证 + 两版 `sample_beta` `0.00e+00` |
| 两版 loss 归约（v1 布尔索引 / v2 3D 乘法） | ✅ 与上游口径一致 |
| v1 的 joints（arm14 + effector2 = 16） | ✅ 与 v1 yaml:9-11 一致 |
| v2 的 max dims（55） | ✅ 与 v2 yaml:63-64 一致 |
| 两版 chunk_size（50）/ tokenizer_max_length（72） | ✅ 与上游一致 |
| v2 `end.position` 之外，v2 的 norm_type 逐关节配置 | ✅ 与 yaml:22-25 一致 |

---

## 5. 证据不足项

| 项 | 原因 |
|---|---|
| 真实 Qwen BPE tokenizer 的精确 id / chat template 展开 | 环境无权重缓存，`AutoTokenizer.from_pretrained` 失败 |
| Qwen3-VL ImageProcessor 源码 | 本机 transformers 4.51.3 无 `qwen3_vl`；用 Qwen2-VL processor 外推 |
| deepstack（索引 5/11/17）在教学 2 层下的等价性 | 结构上无法复现 |
| 上游 v2 checkpoint 的实际 config 覆盖 | 需真实权重确认 `use_qwen3_chat_template` 等 |
| `end.position` 缺失对收敛/部署的实际影响 | 无法与上游权重对齐测试 |

---

## 6. 评分

| 维度 | 九阶段自评 | 本轮独立 |
|---|---|---|
| 核心算法机制一致性 | 96 | **90**（MoE aux 跨层 sum/mean） |
| 整体架构一致性 | 96 | **94** |
| 数据流向一致性 | 95 | **62**（v1 max dims 32→75；v2 effector 断裂；v2 end.position 缺失） |
| Tensor Shape 与语义 | 96 | **78**（v1 32 vs 75；v2 16 vs 30 布局） |
| 训练流程一致性 | 93 | **88** |
| 推理流程一致性 | 97 | **93**（tokenizer 跨进程不确定） |
| 教学化缩小合理性 | 94 | **90**（图像归一化缺失） |
| 笔记本运行能力 | 98 | **98** |
| **加权总分** | **95** | **≈ 72** |

**说明**：drops 主要来自「数据维度不一致」——
而这正是用户自 Round 2 起反复强调的第一要求。

---

## 7. 修复优先级建议（本轮未执行）

| 优先级 | 项 | 修复要点 | 预计影响 |
|---|---|---|---|
| **P0** | v1 max dims 32→75 | `config.py` 改 75；同步 `verify_dims` 期望、docstring、README；确认 `state_proj`/`action_out_proj` 宽度随之变化 | 数据维度真正对齐 |
| **P0** | v2 effector 通道 | `data.py` 两处 `[12:14]`→`[14:16]`（若 P0-3 修复则变为 `[28:30]`）；**并补 effector 数值断言到 v2 自检** | 夹爪通道不再是常数 |
| **P0** | v2 `end.position` 占位 | `joint_max_dims` 加 `end.position:14`；`padded_dim` 16→30；`joint_layout` 改为 `[(0,12),(28,2)]`；M-RoPE/数据构造同步 | 与上游布局一致 |
| **P1** | 图像 rescale/normalize | 在 `prepare_images` 加 `(x-mean)/std`（v1 用 CLIP、v2 用 0.5） | 输入分布对齐 |
| **P1** | tokenizer 确定性 | 用 `zlib.crc32` 或固定哈希替换 `hash()` | 训练/推理跨进程一致 |
| **P1** | MoE aux | `aux/num_layers` 或用 list 后 `.mean()` | 与上游同量级 |
| **P2** | 自检补强 | v2 加 effector 数值断言；mrope 断言验证 stride-3 布局；regression 梯度断言精确化 | 防回归 |
| **P2** | 文档清理 | v2 README 过时章节；两版注释死声明 | 可维护性 |

---

## 8. 本轮方法论收获

### 收获一：核对配置必须看「**实际使用的 yaml**」，不能看 argument 默认值

v1 的 `max_state_dim=32` 错误存活了九轮，因为历轮核对的都是
`arguments.py` 的默认值 32，而 yaml 覆盖成 75。

> **教训十一**：配置核查要追到「实际生效的那一层」——
> 命令行 > yaml > 代码默认值。教学版声明「跟随 yaml」，就必须用 yaml 的值。

### 收获二：一个版本修过的 bug 必须显式检查另一个版本

v1 的 effector bug 在第八轮修了，v2 从未同步，而 v2 的自检也没有对应断言。

> **教训十二**：修复后要检查「同类问题在另一实现里是否存在」，
> 并把断言同步到两边的自检。

### 收获三：变异测试必须「完整复现 bug」

deep-tests 的 `effector_stats` 变异只改了 `compute_norm_stats`，没改 `__getitem__`，
导致变异后自检仍通过——但这**不能**证明自检无效。
我完整复原两处后，v1 regression 正确失败（`std=0.0000`）。

> **教训十三**：变异测试的变异体必须与真实 bug 等价，
> 否则会得出「自检无效」的错误结论。

### 收获四：变异测试暴露了 3 个真实盲区

我收集了 deep-tests 的变异矩阵（v2，4 个自检目标 × 多个变异）：

| 变异 | 是否被自检捕获 |
|---|---|
| `mask_reverse`（掩码取反） | ✅ regression(4) + mechanism(5) |
| `clamp_broken` / `woclip_broken` | ✅ verify_dims |
| `vlm_causal_ignore` / `always_on` | ✅ verify_dims |
| `mrope_off` | ⚠️ 仅 mechanism(1) |
| **`effector_stats`** | ❌ **全部通过**（v2 无 effector 断言） |
| **`boundary_embed_off` / `boundary_embed_zero`** | ❌ **全部通过** |
| **`nesterov_off`** | ❌ **全部通过** |

这直接量化了「自检覆盖缺口」：7 类变异里 3 类完全没有被任何自检捕获。

### 收获五：自检「通过」不等于「覆盖」

v2 的自检全部通过，但 effector 通道是常数、padded 布局与上游不符。
因为自检只检查了「形状/位置」，没检查「数值语义」。

> **教训十四**：自检要覆盖「数值语义」而不只是「形状」。
