# 第九阶段：全面核查报告

- 核查对象：`learn_lingbot_vla`（v1）、`learn_lingbot_vla_v2`（v2）
- 前序：第八阶段修复后自评 94 分
- 本轮方式：**独立运行全部自检 → 逐项复算上轮修复 → 专查「修复引入的新问题」→ 跨版本一致性**
- 日期：2026-12-02

---

## 0. 结论

> # ✅ **有条件通过（95 / 100）**
> 上轮 4 项 P0 修复**全部独立复算通过**；本轮发现 **2 项新问题**，已修复。

| 类别 | 结果 |
|---|---|
| 上轮 P0 修复复算 | 4/4 通过（q_norm `0.00e+00`、merger `0.00e+00`、prefix 225、effector 非常数） |
| 修复引入的新问题 | **2 项**（1 项 P1、1 项 P2），已修 |
| 跨版本一致性 | flow matching / sample_beta / Euler 全部一致 |
| 全部自检 | 7/7 通过 |

---

## 1. 上轮 P0 修复的独立复算

### A1：v2 q_norm / k_norm ✅

```python
# 自己按上游公式重算
def rms(t, w, eps):
    f = t.float()
    return (w * f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)).to(t.dtype)

mine = blk.vlm_q_norm(q_raw)
ref  = rms(q_raw, blk.vlm_q_norm.weight, cfg.rms_norm_eps)
```
```
q_norm vs 上游公式: 0.00e+00   dim=(32,) = head_dim ✓
```

### A2：v2 merger per-patch LayerNorm ✅
```
normalized_shape = (128,) = 单 patch hidden ✓
与 F.layer_norm 公式 max|diff| = 0.00e+00 ✓
```

### A3：v2 vision boundary tokens ✅
```
prefix = 225 ✓   pad 全 True ✓
M-RoPE: cam0 start@0 / img 1..49 / end@8 / cam1 start@9 / 文本首@27 ✓
t 通道单调不减 ✓
```

### A4：v1 effector 通道 ✅
```
norm_stats effector q01 = [0.013, 0.185]   ← 不再是 [0,0]
norm_stats effector q99 = [0.778, 0.908]
state[14:16] 均值/std = 0.160/0.640        ← 不再是常数 -1
action[14:16] std = 0.469
state[12:14] (pad) 全零 ✓
```

---

## 2. 本轮发现的新问题

### 【P9-1｜中】v2 boundary token 与 BOS/字符 id 冲突

**发现方式**：检查 boundary token 实际使用的 embedding id。

**问题**：
```python
# config.py（修复前）
vision_start_token_id: int = 1
vision_end_token_id:   int = 2

# data.py SimpleTokenizer
BOS = 1
toks = [self.BOS] + [(hash(c) % (vocab_size - 2)) + 2 for c in text[5:]]
#                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^ 字符映射到 [2, vocab)
```

- `vision_start = 1` 与 **BOS = 1** 撞车
- `vision_end = 2` 与**某个普通字符**撞车

实测普通文本确实产生 id=1：
```
普通文本 token id 范围: 1..3019
是否包含 1/2: True / False
```

**后果**：同一个 embedding 既当「图像开始标记」又当「文本词」，
boundary token 的语义被污染。这是上轮实现 boundary token 时引入的缺陷。

**修复**：
1. `config.py`：boundary token 移到词表**末尾保留区**
   ```python
   vision_start_token_id: int = -2    # 解析为 vocab_size-2
   vision_end_token_id:   int = -1    # 解析为 vocab_size-1
   + property vision_start_id / vision_end_id
   ```
2. `data.py`：tokenizer 字符映射改为 `[2, vocab-2)`，不再占用保留区
   ```python
   toks = [self.BOS] + [(hash(c) % (self.vocab_size - 4)) + 2 for c in text[5:]]
   ```

**验证**：
```
vision_start_id = 4094 (vocab_size-2) ✓
vision_end_id   = 4095 (vocab_size-1) ✓
文本 token 最大 id = 3504 < 4094  ✓
文本是否含 boundary id: False ✓
```

**防复发**：`verify_dims` 新增 2 条断言。

---

### 【P9-2｜中】v1 `evaluate` 的修复未生效

**发现方式**：用 `inspect.getsource` 检查实际代码，而非相信报告。

```python
>>> 'joint_mask' in inspect.getsource(evaluate)
False                    # ← 上轮声称已修，实际没有
>>> ':d]' in inspect.getsource(evaluate)
True                     # ← 仍在用连续前缀切片
```

**原因**：上轮执行替换脚本时被中断，该处修改**没有写入文件**，
而报告里已写成"已修复"。这是**报告与代码不一致**的流程缺陷。

**后果**：`evaluate` 用 `[0:14]` 切片，把 2 个 arm padding 维算进误差、
把 2 个真实 effector 维排除 —— 报告的 action MAE 不是真实动作维误差。

**修复**：
```python
jm = batch.get("joint_mask")
if jm is not None:
    m_ = jm.unsqueeze(1).expand(-1, pred.size(1), -1).to(pred.dtype)
    err = ((pred - batch["actions"]).abs() * m_).sum() / m_.sum().clamp(min=1)
else:
    d = cfg.real_action_dim
    err = (pred[:, :, :d] - batch["actions"][:, :, :d]).abs().mean()
```

**验证**：修改后 `regression` 通过，effector 相关断言全部生效。

---

## 3. 跨版本一致性核查

| 项 | v1 | v2 | 结论 |
|---|---|---|---|
| flow matching `x_t = t·n+(1-t)·a` | ✓ | ✓ | 端点验证 t=0→actions、t=1→noise |
| `u_t = noise - actions` | ✓ | ✓ | 一致 |
| `sample_beta(1.5, 1.0)` | ✓ | ✓ | 两版 `max\|diff\| = 0.00e+00` |
| 时间压缩 `t*0.999+0.001` | ✓ | ✓ | 范围 [0.0111, 0.9976] |
| Euler 积分 | 10 步 | 10 步 | `dt=-0.1`，循环 10 次 ✓ |
| KV cache 数值等价 | ✓ | ✓ | v2 `7.15e-07`（boundary 下重验） |
| vlm_causal 掩码方向 | 双向 | 因果 | v2 `M[0,0,1]=False`、`M[0,1,0]=True` ✓ |

---

## 4. 本轮额外核查确认无误的项

| 项 | 结论 |
|---|---|
| Qwen3-VL vision 是否有 window attention | **无**（config 中无 `window_size`），教学版 v2 未实现是**正确**的 |
| v1 window attention | 与上游 `get_window_index` 数学等价（4 窗 × 64 patch） |
| padding 位输出是否需约束 | 上游**不约束**（只输出 `max_action_dim`，靠 joint_mask 屏蔽 loss），教学版一致 |
| deepstack 是否该实现 | 上游把 vision 中间层注入 LLM 前 3 层；教学版 VLM 仅 2 层，结构上无法复现，属**已声明的规模限制** |
| v2 训练收敛 | 300 步 loss 0.838（lr=1e-4 对齐上游） |
| v1 训练收敛 | 600 步 1.02 → 0.605 |
| 资源 | v1 38ms/0.26GB/4.75M；v2 95ms/0.33GB/19.61M |

---

## 5. 全部自检结果

| 检查 | v1 | v2 |
|---|---|---|
| `verify_dims` | ✅ | ✅（含 P9-1 新断言） |
| `regression` | ✅ 10 项 | ✅ 10 项 |
| `mechanism_check` | ✅ | ✅ |
| `moe_check` | — | ✅ |

---

## 6. 评分

| 维度 | 八阶段修复后 | 本轮 |
|---|---|---|
| 核心算法机制一致性 | 96 | **96**（复算通过，无回退） |
| 整体架构一致性 | 95 | **96**（boundary token 语义修正） |
| 数据流向一致性 | 93 | **95**（effector 复核 + boundary id 修正） |
| Tensor Shape 与语义 | 96 | **96** |
| 训练流程一致性 | 92 | **93**（evaluate 口径修正） |
| 推理流程一致性 | 97 | **97** |
| 教学化缩小合理性 | 94 | **94** |
| 笔记本运行能力 | 98 | **98** |
| **加权总分** | **94** | **95** |

---

## 7. 本轮的方法论收获

### 收获一：必须验证「修复真的写进了文件」

上轮 `evaluate` 的修复**没有保存**，但报告已写"已修复"。
本轮用 `inspect.getsource` 检查**实际运行时代码**才发现。

> **教训九**：修复后必须用「读回实际代码 / 运行时反射」确认，
> 而不是相信「我执行过替换脚本」。

### 收获二：新增机制要检查「id 空间冲突」

boundary token 是上轮新增的，实现时只考虑了维度对不对，
没检查它占用的 id 是否与已有 token 冲突。

> **教训十**：引入新的特殊 token / 特殊 id 时，
> 必须检查它与现有 id 分配空间是否重叠。

### 收获三：区分「缺陷」与「规模限制」

deepstack 在 2 层 VLM 里结构上无法复现——这不是缺陷，是规模限制。
审计时必须区分两者，否则会把「无法实现」误判为「实现错误」。

---

## 8. 仍未消除的差距（与上轮相同）

| 项 | 性质 |
|---|---|
| Tokenizer 字符级替代 | 教学取舍（上游 vocab 151936） |
| 模型深度 36 → 2 层 | A 类缩小 |
| deepstack 注入 | 规模限制（需 ≥3 层 VLM） |
| 训练并行 / dist_muon | 工程简化 |
| `get_rope_index` 多图/视频边界 | 部分覆盖 |
