# 审计问题定点修复 —— 修改追踪记录

- 基准：`AUDIT_蚂蚁灵波VLA教学版.md`
- 本轮修复：P4、P5（P1/P2/P3 已于上一轮修复，本轮做**数值层面复核**）
- 验证方式：全部实际运行，非静态阅读
- 日期：2026-12-02

---

## 总览

| 编号 | 问题 | 本轮状态 | 验证证据 |
|---|---|---|---|
| P1 | 图像 embedding 缩放与原版相反 | ✅ 已验证修复 | `max|diff| = 0.0`（prefix 图像部分 == vision 直接输出） |
| P2 | Vision 缺 2D-RoPE | ✅ 已验证修复 | patch(0,1) vs patch(1,0) 编码差 0.1428（真 2D） |
| P3 | v2 头数不等仍拼接 | ✅ 已验证修复 | 断言拦截 + 梯度范数 10.35 |
| **P4** | 推理未用 KV cache | ✅ **本轮新修复** | 相对误差 2.24e-07，加速 2.2-2.7x |
| **P5** | v2 joint_mask 2D | ✅ **本轮新修复** | 固定种子下差异 0.00e+00 |
| P6 | tokenizer 替代 | 保留（已声明） | — |
| P7 | Muon 简化 | 保留（已声明） | — |
| P8 | action_is_pad 未讲解 | 保留（文档） | — |

---

## P1 —— 图像/语言 embedding 缩放

| 项 | 内容 |
|---|---|
| **原始代码位置** | `learn_lingbot_vla/tinyvla/model.py::VisionEncoder`<br>`learn_lingbot_vla_v2/tinyvla2/model.py::VisionEncoder` |
| **原始问题** | PatchMerger 之后乘 `1/sqrt(vlm_hidden)` |
| **原版证据** | `modeling_lingbot_vla.py:1549-1600`（训练实际路径 `LingbotVlaPolicy → FlowMatching`）的 `embed_prefix` **无任何缩放**；`awk 'NR>=1548&&NR<=1600' ... \| grep sqrt` 为空 |
| **为何会错** | 缩放出在 `modeling_pi0.py`（PaliGemma 分支），且该分支在 `embed_prefix` 里又乘回 `sqrt(hidden)`，净效果 = 1 |
| **修改方案** | 删除 `self.scale` 及其乘法 |
| **修改内容** | 删除 `self.scale = 1.0 / math.sqrt(cfg.vlm_hidden)`；`return x * self.scale` → `return x` |
| **验证结果** | ✅ 通过。`embed_prefix` 中图像部分与 `vision()` 直接输出 **max\|diff\| = 0.0**；vision/lang std 比 0.197（量级可比，符合无缩放） |
| **原理一致性** | ✅ 恢复原版机制 |
| **未解决问题** | 无 |

---

## P2 —— Vision Encoder 2D-RoPE

| 项 | 内容 |
|---|---|
| **原始代码位置** | `learn_lingbot_vla/tinyvla/model.py` |
| **原始问题** | ViT 内部只有可学习绝对位置编码，缺 2D 旋转位置编码 |
| **原版证据** | `qwenvl_in_vla.py::Qwen2_5_VisionRotaryEmbedding` + `rot_pos_emb(grid_thw)`：对 patch 的行/列分别编码后拼接 |
| **修改方案** | 新增 `VisionRotaryEmbedding`，行/列角交错拼接，应用到 q/k |
| **修改内容** | 新增类 + `_apply_rope_vision()`；`_VisionBlock.forward` 增加 `cos/sin` 参数 |
| **验证结果** | ✅ 通过。patch(0,0) vs (0,1) 差 0.0714（变列）；(0,0) vs (1,0) 差 0.0714（变行）；**(0,1) vs (1,0) 差 0.1428 ≠ 0 → 行列被区分，是真 2D 编码** |
| **原理一致性** | ✅ 位置建模机制恢复 |
| **未解决问题** | ⚠️ **窗口注意力 / global-local 混合**（`fullatt_block_indexes=[7,15,23,31]`）仍未复现，属于已声明的简化（B 类） |

---

## P3 —— v2 头数约束

| 项 | 内容 |
|---|---|
| **原始代码位置** | `learn_lingbot_vla_v2/tinyvla2/config.py`、`model.py::JointBlockV2` |
| **原始问题** | VLM=16 头、expert=32 头，再把 VLM 线性投影到 32 头硬拼。这是**教学版自创的层**，原版不存在 |
| **原版证据** | `modeling_lingbot_vla_v2.py:331-355`：`q` 形状 `(B,L,H,D)`，`torch.cat(dim=1)` 要求第 2 维相等。实测 16 vs 32 直接报错：`Sizes of tensors must match except in dimension 1` |
| **证据不足说明** | 上游 `action_num_attention_heads=32`，但 Qwen3-VL-4B 原生头数仓库内**无法确认**（缺 model config 实文件）→ 该参数的真实取值**未证实** |
| **修改方案** | 强制两边同头数 + 断言；32 头降级为「待证实」不给默认值 |
| **修改内容** | `action_num_attention_heads: 16`；新增 `__post_init__` 断言；删除 VLM→32 头的投影层 |
| **验证结果** | ✅ 通过。`TinyVLA2Config(action_num_attention_heads=32)` 被断言拦截；前向 loss `(2,50,55)`、梯度范数 10.35 |
| **原理一致性** | ✅ 结构自洽（不再有原版没有的层） |
| **未解决问题** | ⚠️ 32 头的真实语义**证据不足**，已在报告标注 |

---

## P4 —— 推理 KV cache（本轮新修复）

| 项 | 内容 |
|---|---|
| **原始代码位置** | `learn_lingbot_vla/tinyvla/model.py::TinyVLA.sample_actions` |
| **原始问题** | 10 步去噪每步都 `embed_prefix` + 跑完整 315 长度联合注意力。原版是「prefix 只前向一次、填 KV cache，之后每步只算 suffix」 |
| **原版证据** | `modeling_lingbot_vla.py::sample_actions`：先 `forward(inputs_embeds=[prefix_embs, None], fill_kv_cache=True)`；`predict_velocity` 里 `inputs_embeds=[None, suffix_embs], fill_kv_cache=False`。`handle_kv_cache` 用 `cat([cached_k, k], dim=1)` |
| **修改方案** | 在 `JointBlock` 加入 `past_kv/use_cache/fill_kv_cache` 三参数，严格复刻 `handle_kv_cache`；新增 `build_prefix_cache()` 与 `predict_velocity()`；`sample_actions` 改为 cache 流程并保留 `use_cache=False` 旧路径作对照 |
| **修改内容** | ① `JointBlock.forward` 支持两路任一为 `None`（cache 场景只跑 suffix）<br>② cache 存于 `past_kv["k"]/["v"]`，`cat(dim=1)` 拼在序列维<br>③ 新增 `build_prefix_cache()`<br>④ 新增 `predict_velocity()`，复刻三个细节：prefix 对 suffix 全可见、position_ids 从 prefix 有效长度之后编号、VLM 输入为 None<br>⑤ `sample_actions(use_cache=True)` 默认走 cache |
| **验证结果** | ✅ cache K 形状 `(4, 264, 2, 128)` = (B, prefix_len, kv_heads, head_dim)<br>✅ 与完整前向**相对误差 2.24e-07**（float32 精度级，数学等价）<br>✅ 加速 **2.2~2.7x**<br>✅ 内存 0.71-0.8 GB |
| **原理一致性** | ✅ 恢复原版推理流程（含 prefix 只算一次这一核心优化） |
| **未解决问题** | ⚠️ v2 的推理**仍是每步完整前向**，未实现 cache（v2 上游的 flex_cached 依赖外部 kernel，本机无法验证其数值行为） |

**P4 的复刻细节说明**（三个易错点）：

```python
# ① 掩码：suffix 对 prefix 全可见（不是复用训练时的 cumsum 规则）
prefix_pad_2d = prefix_pad[:, None, :].expand(b, suffix_len, prefix_len)
full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

# ② position_ids 接在 prefix 有效长度之后
prefix_offsets = torch.sum(prefix_pad, dim=-1)[:, None]
position_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1

# ③ VLM 侧传 None —— 它的 K/V 来自 cache，不重算
_, exp_x, _ = blk(None, exp_x, full_att_2d, position_ids, past_kv=kv, ...)
```

---

## P5 —— v2 joint_mask 3D（本轮新修复）

| 项 | 内容 |
|---|---|
| **原始代码位置** | `learn_lingbot_vla_v2/tinyvla2/data.py::__getitem__`<br>`learn_lingbot_vla_v2/tinyvla2/train.py::compute_loss` |
| **原始问题** | mask 为 2D `(dim,)`，loss 里再 `unsqueeze(1).expand()` 成 3D 后布尔索引 |
| **原版证据** | `data/vla_data/utils.py:611`：`chunk_joint_mask = action_joint_mask.unsqueeze(0).repeat(chunk_size, 1)` → `(chunk, dim)`<br>`modeling_lingbot_vla_v2.py:1291-1300`：`assert len(joint_mask.shape) == 3`；`masked = losses * joint_mask`；`loss = masked.sum() / joint_mask.sum().clamp(min=1)` |
| **修改方案** | 数据侧产出 `(chunk, dim)`（collate 后 `(B,chunk,dim)`）；loss 改为上游的乘法 + `sum/sum` 归一 |
| **修改内容** | ① `jm = np.tile(jm_1d, (cfg.chunk_size, 1))`<br>② `compute_loss` 加 `assert jm.dim()==3`，改 `masked.sum()/jm.sum().clamp(min=1)`<br>③ `evaluate` 取 `[0,0]` 得 2D 视图<br>④ `verify_dims` 期望改为 `(chunk, dim)` 并增加「各 chunk 步 mask 一致」检查 |
| **验证结果** | ✅ shape `(2, 50, 55)` 维度数 3<br>✅ 固定 noise/time 下与旧口径**差异 0.00e+00**（完全等价）<br>✅ 1400 个 True = 2×50×14，符合预期 |
| **原理一致性** | ✅ 形状语义与归一化口径均与上游一致 |
| **未解决问题** | 无。但 `loss_type` 带 `"repeat"` 的变体（`joint_mask.repeat(2,1,1)`）未实现——robotwin 配置未启用该变体 |

---

## 保留的简化（本轮不改，属已声明项）

| 编号 | 内容 | 分类 |
|---|---|---|
| P6 | `SimpleTokenizer` 字符 hash 替代 BPE | B（已声明） |
| P7 | `Muon` 简化实现（NS 迭代 + momentum） | B（已声明） |
| P8 | `action_is_pad` 未参与 loss（**与上游一致**，仅缺讲解） | B（教学完整性） |
| P2 余留 | Vision 窗口注意力未复现 | B（已声明） |
| P4 余留 | v2 推理未用 cache | B（已声明） |

---

## 本轮额外发现（验证过程中暴露，非审计报告所列）

### 发现 1：末层 VLM 参数无梯度 —— **不是 bug，是双流语义**

回归测试最初断言「所有参数都有梯度」并失败，缺失 9 个（`blocks.1.vlm_o/n2/up/down` + `vlm_norm`）。

**调查结论**：原版 loss 只由 `suffix_out`（expert 路径）算出
（`modeling_lingbot_vla.py:1714, 1732-1735`），`outputs_embeds[0]`（VLM 路径）
不进入主 loss。因此**最后一层 VLM 的输出侧残差分支在任何实现上都拿不到梯度**。

3 层模型实测验证了这个规律：
```
layer0: 13/13 个 VLM 参数有梯度
layer1: 13/13 个 VLM 参数有梯度
layer2:  5/13 个 VLM 参数有梯度   ← 仅末层输出侧缺失
```

**处置**：修正回归判据，不是修模型。判据改为「除末层 VLM 输出侧外全部有梯度，
且非末层 VLM 参数必须全有梯度」。

### 发现 2：MoE 专家梯度为 0 —— **正常稀疏性**

v2 回归中 3/8 个专家在某 batch 无梯度。这是 top-k 路由的正常结果（该 batch 没把
token 路由给它们），原版 eager 实现同样如此。判据已单独区分并打印实际路由情况。

### 发现 3：float32 精度导致的「等价性误判」

P5 验证时阈值设为 `< 1e-9` 曾判失败，实际差异 `1.19e-07` 恰为 `float32 eps`。
**教训**：等价性判据必须用**相对误差**并参考 dtype 精度，不能拍一个绝对值。

---

## 验证矩阵（全部实际执行）

| 检查项 | v1 | v2 |
|---|---|---|
| 1 语法（AST 解析全部 .py） | ✅ | ✅ |
| 2 模块导入 | ✅ | ✅ |
| 3 前向传播 | ✅ | ✅ |
| 4 Tensor Shape | ✅ | ✅ |
| 5 数据流完整性 | ✅ | ✅ |
| 6 注意力掩码语义 | ✅ | ✅ |
| 7 梯度传播（按双流/MoE 语义） | ✅ | ✅ |
| 8 推理流程（含 cache 等价性） | ✅ | ✅ |
| 9 资源占用（< 4GB） | ✅ 0.71GB | ✅ 0.79GB |
| 10 教学演示功能 | ✅ | ✅ |
| 训练收敛回归 | ✅ 1.05→0.52 | ✅ 0.95→0.85 |

**一键复现**：
```bash
cd learn_lingbot_vla     && python -m tinyvla.regression
cd learn_lingbot_vla_v2  && python -m tinyvla2.regression
```

---

## 尚未解决的问题（明确标注，不宣称已修复）

| 项 | 状态 | 原因 |
|---|---|---|
| Qwen3-VL-4B 真实头数 | **证据不足** | 仓库无 model config 实文件，需下载权重 |
| 上游 v2 若头数确实不等，其对齐机制 | **证据不足** | 未找到对应代码，可能在我未读到的分支 |
| 论文中 MoE / AdaRMSNorm 的公式表述 | **证据不足** | 未逐页核对 `assets/*.pdf` |
| 上游 `flex_cached` 注意力的数值行为 | **证据不足** | 依赖外部 kernel（`robby_moe` 等），本机无法运行 |
| Vision 窗口注意力 | **未实现** | 已声明为 B 类简化 |
| v2 推理 KV cache | **未实现** | 依赖 flex_cached，无法验证等价性 |
| 预训练阶段细节 | **证据不足** | 仓库只提供 post-training 配置 |
