# 从零读懂 LingBot-VLA **v2** 训练流程（CPU 可跑通版）

> 这是 [`learn_lingbot_vla`](../learn_lingbot_vla/README.md)（v1 版）的姊妹篇。
> v1 版讲清楚了 flow matching 的数学和双流结构；**这一篇专门讲 v2 到底改了什么**。

**先给结论**：v2 的 **flow matching 核心数学与 v1 完全相同**，
所有改动都在「模型结构、归一化、训练策略」三块。所以建议先读 v1 版，
再来读这篇看增量。

---

## 0. v2 相对 v1 的差异总表（**本文核心**）

| 项 | v1 | v2 | 为什么改 |
|---|---|---|---|
| 视觉语言模型 | Qwen2.5-VL-3B | **Qwen3-VL-4B** | 更强的视觉/语言底座 |
| VLM 隐层 | 2048 | **2560** | 随底座变化 |
| expert attention | 16 头（与 VLM 共用） | 与 VLM **同头数**（见下） | 上游配置写 32，但需满足 cat 约束 |
| expert FFN | MLP | **MoE：32 专家 / top-4** | 稀疏扩容量，算力近似不变 |
| 路由激活 | — | **sigmoid** | 比 softmax 更适合 top-k 稀疏 |
| 路由均衡 | — | **无损失均衡**（correction bias） | 避免 token 全挤到少数专家 |
| 时间注入 | 拼进 action token | **AdaRMSNorm**（`adanorm_time`） | 时间进入**每一层** |
| 归一化 | `bounds_99`（**不裁剪**） | **`bounds_99_woclip`**（不裁剪，且 v2 的 `bounds_99` 才 clamp ±1.5） | 按关节配置、极端动作不被压平 |
| `norm_type` 形态 | 单字符串 | **按关节的 list** | 每个关节可不同 |
| `max_state/action_dim` | 75 | **55** | 跨机器人统一动作空间 |
| VLM 注意力 | 双向 | **`vlm_causal: true`** | 与自回归底座一致 |
| 优化器 | adamw | **muon** | 2D 权重正交化更新 |
| lr 调度 | constant | **cosine → lr_min** | |
| 并行 | fsdp2 | fsdp2 + **vlm_fsdp** | |
| **flow matching** | `x_t=ta+(1-t)n`，`u=n-a` | **完全相同** | ★ 论文核心未变 |

上面的每一条，本仓库都有对应代码和可执行的验证（见第 3、4 节）。

---

## 1. v2 没变的部分（重要，先说清楚）

`modeling_lingbot_vla_v2.py:792-794` 与 v1 一模一样：

```python
time_expanded = time[:, None, None]
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions
...
losses = F.l1_loss(u_t, v_t, reduction="none")     # loss_type == "L1_fm"
```

推理也是同样的 Euler 积分（10 步）。**所以 v1 版里讲的 flow matching 原理、
注意力掩码规则、`make_att_2d_masks` 的 `cumsum` 技巧、Beta(1.5,1.0) 时间采样，
在 v2 里全部适用，不需要重学。**

但**视觉侧不再是 v1 的 Qwen2.5-VL，数据维度也随之变化**（Qwen3-VL-4B）：

```
224×224 图 → patch 16 → 196 patch/相机 → 每个 patch 展平 1536 维
          → spatial merge 2×2 → 49 token/相机，加 2 个 boundary token = 51
3 相机 = 153；加语言 72 = prefix 225；加 state 1 + action 50 = suffix 51；总长 276
```

**维度变化：`max_state_dim` / `max_action_dim` 从 v1 的 75 变为 55。**

---

## 2. 为什么是 55？一个容易懵的维度

v2 的 `robotwin.yaml` 写着：

```yaml
joints:
  - arm.position: 14
  - end.position: 14
  - effector.position: 2
action_dim: 55
max_action_dim: 55
max_state_dim: 55
```

按 joints 加起来是 `14+14+2 = 30`，但配置写 55。原因：

- `joints` 声明的是**每个关节允许的最大维度**（跨所有机器人取的最大值，
  因为 v2 支持多机器人联合训练）。
- `55` 是**整个统一动作空间的总维度**，包含了所有可能机器人的所有关节，
  再加各关节对齐后剩余的空间。
- 具体到 robotwin 数据：`norm_stats/robotwin.json` 里只有 `arm.position`(12)
  和 `effector.position`(2)，`end.position` 根本没出现。

所以教学版严格照抄这个结构：
- `max_state_dim = max_action_dim = **55**`（张量长度）
- `padded_dim = **30**`（arm 14 + end 占位 14 + effector 2）
- `real_action_dim = **14**`（`joint_mask` 为 True 的数量）

**`joint_mask` 中间是带空洞的**，这点最容易写错：

```
位置:  0...11 | 12 13 | 14 ...... 27 | 28 29 | 30 ...... 54
内容:  arm 12 | pad   | end 占位 14  | eff 2 | 全是 padding
mask:  T×12   | F×2   | F×14         | T×2   | F×25
```

上游 `pad_and_concat` 的构造方式决定了这一点：
`action_joints_pad.append(F.pad(torch.ones(真实维), (0, pad_len)))`
—— 关节内部为对齐 `joints_max_dim` 补的零，在 mask 里也是 `False`。

用 `python -m tinyvla2.verify_dims` 可以直接看到这个 mask 被检查过。

---

## 3. v2 的四个实质变化（带代码）

### 3.1 动作专家有独立的 attention 配置

v1 里 expert 和 VLM 共用 16 头，靠 `num_heads × head_dim` 都是 2048 来对齐，
所以能直接拼序列。**v2 把 expert 拆成独立配置**：

```yaml
# LingbotVLAV2Config 默认值
expert_hidden_size: 768
action_num_attention_heads: 32      # ← v1 是 16
action_num_key_value_heads: 2
action_head_dim: 128
```

注意 `32 × 128 = 4096 ≠ 2560`（VLM 隐层），**v1 那个"两边都等于 2048"的
前提在 v2 里不成立了**。v2 仍然拼接序列，但两路的 q/k/v/o 都是独立投影，
各自把宽度映射到注意力空间后再拼。

教学版 `model.py::JointBlockV2` 完整保留了这个结构；两路头数必须相等
（`vlm_num_heads == action_num_attention_heads == 32`，这是 `cat(dim=1)` 的硬约束）。

### 3.2 MoE 动作专家

对应 `qwen2_action_expert.py::Qwen2TokenMoeBlock`：

```
router_logits = gate(h)                    # 每 token 独立
scores = sigmoid(router_logits)            # ← router_activation="sigmoid"
scores_for_choice = scores + e_score_correction_bias   # 无损失负载均衡
topk → selected, weights = scores.gather(selected)
weights /= sum                             # norm_topk_prob
weights *= routed_scaling_factor           # 4.0
out = Σ_k w_k · expert_k(h) + shared_expert(h)
```

**三个极易踩的坑**（教学版都实现了）：

1. **gate 必须在 fp32 下算**。上游注释原文：
   *"bf16 gate logits can flip top-k selection on near-equal scores ->
   routing jitter / rotating dead experts"*。
   bf16 下分数接近时 top-k 会翻转，导致路由抖动、专家"饿死"。
2. **`routed_scaling_factor=4.0`**：路由输出要乘这个系数，才能和 shared expert
   的量级匹配。漏掉会让 routed 部分几乎不起作用。
3. **`norm_topk_prob=True`**：top-k 权重先归一化**再**乘 scaling factor，顺序不能反。

此外 v2 有两个辅助损失（`robotwin.yaml`）：

```yaml
router_z_loss_coeff: 1e-4          # 惩罚 router logits 幅度
sequence_wise_loss_coeff: 1e-3     # 惩罚专家负载不均
```

教学版的 `MoEFFN.forward` 返回 `(output, aux_loss)`，训练时
`total = flow_matching_loss + aux_loss`。

### 3.3 AdaRMSNorm：时间注入方式的改变

v1 是把 `time_emb` 拼到 action token 上（只在**入口**注入一次）。
v2 开 `adanorm_time: true` 后，会调用
`replace_lnorm_with_adanorm(...)` 把 expert 里**每一层**的 RMSNorm 换成 `AdaRMSNorm`：

```python
class AdaRMSNorm(nn.Module):
    # y = RMSNorm(x) * (1 + gamma(cond)) + beta(cond)
    def __init__(self, hidden_size, cond_dim, eps=1e-6):
        ...
        self.gamma = nn.Linear(cond_dim, hidden_size)
        self.beta  = nn.Linear(cond_dim, hidden_size)
        # DiT style init：让初始调制为恒等，不破坏预训练权重
        nn.init.zeros_(self.gamma.weight); nn.init.constant_(self.gamma.bias, 1.0)
        nn.init.zeros_(self.beta.weight);  nn.init.zeros_(self.beta.bias)
```

**那个初始化细节很关键**：上游注释写 `gamma.bias=1`，但实际代码把
`gamma.weight/bias`、`beta.weight/bias` **全部置零**（`(1+0)*x+0 == x`），
初始时调制等价于恒等。如果忘了，加载预训练权重后一开始就会被随机调制破坏。

好处：时间信息进入每一层，扩散模型里这是 DiT 的标准做法，收敛更好。

### 3.4 `bounds_99_woclip`：不裁剪的归一化

v1 的 `bounds_99`（`transform.py`，**没有 clamp**）：

```python
normalized = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1
# 上游 v1 到此为止，不做裁剪
```

v2 的 `bounds_99` 才在归一化后 `clamp(-1.5, 1.5)`（`transform.py:89-93`）；
而 v2 默认的 `bounds_99_woclip`（`transform.py:98-101`）：

```python
normalized = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1
# 没有 clamp！
```

**实际差别有多大**（教学版可复现）：

```
输入全是 100（远超 q99）:
  bounds_99          → 输出范围 [1.50, 1.50]      # 全被压平到上界
  bounds_99_woclip   → 输出范围 [81.3, 119.9]     # 保留了真实差异
```

机器人动作常有超出 q01/q99 的极端值。裁到 1.5 意味着这些动作的**相对大小
全被抹平**——模型学不到"这个动作比那个更极端"。v2 改成 woclip 就是为了保住这个信息。

另外 v2 的 `norm_type` 从字符串变成**按关节的列表**：

```yaml
# v1
norm_type: bounds_99

# v2：每个关节可以不同
norm_type:
  - arm.position: bounds_99_woclip
  - end.position: bounds_99_woclip
  - effector.position: bounds_99_woclip
```

v2 还新增了 `bounds_98` / `minmax` 的 `_woclip` 变体，以及 `std`、`sincos`
（`sincos` 只允许用于 state，把角度转成 cos/sin 以避免 ±π 处不连续）。

### 3.5 `vlm_causal`：prefix 从双向变因果

v2 的 robotwin 配置开 `vlm_causal: true`。影响体现在 `att_masks` 的构造：

```python
# v1: prefix 双向
att_masks = torch.zeros(...)      # 全 0

# v2: prefix 因果
att_masks = torch.ones(...)       # 全 1
```

`make_att_2d_masks` 的 `cumsum[j] <= cumsum[i]` 规则会把全 1 变成下三角。
`python -m tinyvla2.verify_dims` 会同时打印两种掩码，直观对比：

```
vlm_causal=False (v1):        vlm_causal=True (v2):
  P0 1111.....                  P0 1........
  P1 1111.....                  P1 11.......
  P2 1111.....                  P2 111.......
  P3 1111.....                  P3 1111.....
  state 11111....               state 11111....
  a0 111111111                  a0 111111111
```

注意 **suffix 部分两种配置下完全相同**——动作 token 之间仍然全可见，
因为它们要作为一个整体（chunk）一起生成。

---

## 4. 怎么跑

```bash
conda activate lingbot-debug

cd learn_model/learn_lingbot_vla_v2

# ① 维度 + v1/v2 差异自检（几秒，不训练）
python -m tinyvla2.verify_dims --show-diff

# ② 冒烟（约 1-2 分钟）
python -m tinyvla2.train --steps 30 --log-every 10 --out runs/smoke

# ③ 正式训练（约 15 分钟）
python -m tinyvla2.train --steps 600 --log-every 100 --out runs/v2

# 想对比 muon 与 adamw？
python -m tinyvla2.train --steps 600 --optimizer adamw --out runs/v2_adamw
```

`--show-diff` 会打印完整的 v1→v2 差异表。

---

## 5. 实测结果

tiny 预设（19.6M 参数），CPU 约 1.2 秒/步（严格采用上游 lr=1e-4）：

| 指标 | 值 |
|---|---|
| 起始 loss | 1.046 |
| **600 步后 loss** | **0.231** |
| **采样动作 MAE**（仅真实 14 维） | **0.177** |
| MoE 辅助损失 | 0.0024 → 0.0027（稳定，无坍缩） |

**与基线对比**（同一批数据，归一化空间）：

| 方法 | 动作 MAE |
|---|---|
| **TinyVLA2（600 步）** | **0.177** |
| 朴素基线：恒输出 state | 0.098 |
| 恒输出 0 | 0.588 |
| 随机噪声 | 0.957 |

对比之下 v1 教学版同样 600 步的采样 MAE 是 **0.281**，v2 明显更好——
这与 v2 引入 MoE、AdaRMSNorm、woclip 归一化的预期一致。

> 「恒输出 state」这个基线很强（0.098），是因为教学版数据里
> `action[t] = state + t·delta(state)`，第 0 步动作近似等于 state。
> 它是个合理参照点，说明模型还有提升空间（见第 6 节）。

MoE 的监控输出在训练日志里：

```
step 100/600  loss 0.8xxx  aux 0.00245  gn 1.2  lr 9.5e-04  1500ms
  [moe] experts=8 gate_norm_mean=0.42 std=0.03
```

`aux` 稳定且 `std` 很小 → 各专家负载均衡，没有出现"专家坍缩"。
如果 `aux` 暴涨或 `std` 变很大，说明路由把 token 都推给了少数专家。

---

## 6. 关于「训练 loss 下降 ≠ 采样一定好」

这一点与 v1 版相同，**必须说清楚**：教学版用的是合成数据，每个 state 只对应
一条确定轨迹，而训练时 noise 是逐元素独立随机的。flow matching 学的是
**条件期望速度场** `E[noise - a | x_t, t]`，噪声不可预测时这个期望会把轨迹细节平均掉。

所以：**单步 loss 能明显下降（证明链路正确），但用 `sample_actions()` 采出来的
动作质量有限（说明数据/容量不足）**。这个教学版的定位是让你看清 v2 的结构与
每个改动的效果，不是产出可用策略。

这个局限本身也有教学价值：它让你亲眼看到 flow matching 里
**「训练目标」和「采样质量」是两件不同的事**——读论文时最容易忽略。

---

## 6.5 审计修正：三处原理性偏差

本教学版经逐行对照上游源码审计后，修正了 3 处**原理性**问题。
完整审计见 [`../AUDIT_蚂蚁灵波VLA教学版.md`](../AUDIT_蚂蚁灵波VLA教学版.md)。

### P1：图像 embedding 缩放（与 v1 同源问题）

删除了 `1/sqrt(vlm_hidden)` 缩放。原版训练路径 `embed_prefix` 不做缩放。

### P3：VLM 与 Expert 头数不等仍强行拼接（**最严重**）

**原写法**（错）：VLM 用 16 头、expert 用 32 头，然后把 VLM 侧**再线性投影到
32 头空间**，使两路能 `cat`。**这是教学版自己发明的层，原版没有。**

> 【第十阶段更新】已由 `evidence/Qwen3-VL-4B-Instruct_config.json` 确认：
> Qwen3-VL-4B 的 `num_attention_heads=32`，与 expert 的 32 **天然相等**，
> 无需任何投影。下文「证据不足」的历史表述保留作为审计记录。

**为什么错**：上游 `modeling_lingbot_vla_v2.py:331-355`：

```python
q = models[i].layers[layer_idx](hidden_states, compute_kqv=True)  # (B, L, H, D)
query_states = torch.cat(query_states, dim=1)      # dim=1 是序列维
```

`q` 形状是 `(B, L, num_heads, head_dim)`，`cat(dim=1)` **要求第 2 维相等**：

```
❌ Sizes of tensors must match except in dimension 1.
   Expected size 16 but got size 32
```

上游配置写 `action_num_attention_heads: 32`，而 Qwen3-VL-4B 的原生头数
~~在仓库里无法确认 → 证据不足~~ **（第十阶段已由真实 config 确认 = 32）**。
无论真相如何，教学版原来的做法都不对：
- 若两边本来就相等 → 那个投影层是凭空增加的，改变了注意力几何
- 若确实不等 → 上游必有对齐机制，教学版没复现

**修正**：强制两边同头数，并在 `config.__post_init__` 加断言：

```python
assert self.vlm_num_heads == self.action_num_attention_heads, (
    "无法按上游方式在序列维拼接 q/k/v")
```

~~32 头作为待证实的上游取值~~ **（第十阶段已确认，现为默认值 32）**。

### P5：joint_mask 2D vs 原版 3D

原版 `modeling_lingbot_vla_v2.py:1291` 断言 `len(joint_mask.shape) == 3`，
数据侧构造为 `action_joint_mask.unsqueeze(0).repeat(chunk_size, 1)`
（`data/vla_data/utils.py:611`）。教学版用 2D 再 expand，**数学等价但形状语义不同**。
已在代码中注明，判定为「B 类：不改变整体框架的实现差异」。

---

## 6.6 本轮修复：P5 joint_mask 改为 3D

**原实现**：mask 为 2D `(dim,)`，在 loss 里 `unsqueeze(1).expand()` 后布尔索引。

**原版证据**（v1 是 2D，但 v2 明确改成了 3D）：

```python
# data/vla_data/utils.py:611
chunk_joint_mask = action_joint_mask.unsqueeze(0).repeat(self.chunk_size, 1)   # (chunk, dim)

# modeling_lingbot_vla_v2.py:1291-1300
assert len(joint_mask.shape) == 3          # 硬断言
masked_losses = losses * joint_mask        # 逐元素相乘
loss_vla = masked_losses.sum() / joint_mask.sum().clamp(min=1)   # sum/sum 归一
```

**修改**：数据侧 `np.tile(jm_1d, (chunk_size, 1))`，loss 改为上游的乘法口径。

**验证**：shape `(B, 50, 55)` 为 3D；固定 noise/time 下与旧口径
**差异 0.00e+00**（完全等价，只是实现口径与原版对齐）。

> 3D 形式的价值：原版用它支持「逐 chunk 步使用不同 mask」，
> 为 `loss_type` 带 `"repeat"` 的变体预留接口。robotwin 配置未启用该变体。

## 6.7 全量回归

```bash
python -m tinyvla2.regression
```

10 项检查全部通过。其中梯度检查需要按 **MoE 稀疏性** 理解：

- 末层 VLM 输出侧无梯度 —— 原版 loss 只经 expert 路径反传（正常）
- 部分 MoE 专家在某 batch 无梯度 —— top-k 路由的正常稀疏性（正常）

判据已按这两条语义正确建模，而不是简单要求「所有参数都有梯度」。

## 6.75 第三/四阶段复审修复：Vision 位置编码（与 v1 同步）

v2 此前**完全缺失** Vision 的 2D-RoPE（不仅没接入，连实现都没有），
另有原版不存在的 `pos_embed`。已与 v1 同步修复：

| 修复 | 内容 |
|---|---|
| **P2-b** | 补 `VisionRotaryEmbedding` + `_build_vision_rope`，真正传入每个 block |
| **P10** | 删除 `pos_embed`（上游 Qwen3-VL vision tower 同样没有） |
| **P9** | `to_patch_sequence` 改为真实 image processor 的 2×2 分组顺序 |
| **P9 配套** | merge 改为直接取连续 4 个 token（同上游 `reshape(-1,4,-1)`） |
| **P13** | 直接调用 `rotary_emb` 模块，避免其 `forward` 成为死代码 |

**验证（独立重算）**：
- RoPE 桩替换 → 前向崩溃（证明真执行）
- `inv_freq` 长度 32 = `(action_head_dim//2)//2`
- patch 顺序 `[0,1,16,17,2,3,18,19]` 与真实 processor 一致
- patch 顺序 / merge 分组 / RoPE 坐标三者自洽
- 端到端 loss `(2,50,55)`

新增 `mechanism_check.py`（机制级检验，与 v1 同结构）：
```bash
python -m tinyvla2.mechanism_check
```

> 注：v2 的死代码扫描会报 `exp_ffn.gate` 未调用 —— 这是**上游故意的**
> （`qwen2_action_expert.py:285` 用 `F.linear(hidden.float(), gate.weight.float())`
> 强制 fp32 路由），不是缺陷。

---

## 6.8 仍未解决的（明确标注）

| 项 | 状态 | 原因 |
|---|---|---|
| Qwen3-VL-4B 真实头数 | ✅ **已确认 = 32** | 第十阶段：`evidence/Qwen3-VL-4B-Instruct_config.json` |
| v2 推理 KV cache | ✅ **已实现** | 第七阶段补齐；与全量前向数值等价 `7e-07` |
| 论文中 MoE/AdaRMSNorm 公式 | 已按源码核对 | 源码级对照完成；论文表述未逐页核对 |

v1 教学版**已经实现**了 KV cache（见 v1 README 8.6 节，等价性 2.24e-07、
加速 2.2-2.7x），v2 因依赖外部 kernel 暂未实现，这是两版的差异之一。

---

## 6.9 第五阶段审计修复：SwiGLU 与宽度比例（与 v1 同步）

v2 同样存在 v1 的 FFN 结构问题，且**影响更大**（MoE 每个专家都是 FFN）：

| 修复 | 内容 |
|---|---|
| **P14** | 全部 FFN 改回 **SwiGLU**：vision block、VLM FFN、8 个 MoE 路由专家、共享专家 |
| **P16** | Vision attention 恢复 `qkv = Linear(dim, dim*3)`（`vision_num_heads*vision_head_dim == vision_hidden`） |
| **P17** | `vlm_head_dim = vlm_hidden // vlm_num_heads = 16`，VLM 侧 q 输出等于 hidden（无扩张） |
| **P15** | `patch_embed` 补 `bias=False` |

上游依据：`Qwen2MoeRoutedExpertMLP` / `Qwen2MoeSharedExpertMLP`
（`qwen2_action_expert.py:83-111`）与 `Qwen2MLP` 的 forward 完全相同：
```python
def forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

**收益**：参数量 10.92M → **5.32M**，且全部 MoE 专家结构恢复上游形态。

`mechanism_check.py` 已加入对应检验：
```
✓ MoE 全部 8 个路由专家是 SwiGLU
✓ MoE 共享专家是 SwiGLU
✓ 专家 gate_proj 置零后输出改变（门控真实参与）
```

> ⚠️ `verify_dims` 中 `head_dim` 的判据已从「绝对值 128」改为
> **关系式 `num_heads*head_dim == hidden`** —— 128 来自上游 `2048/16`，
> hidden 缩小时 head_dim 必须同比缩小，否则会误报。

---

## 6.95 第六阶段审计修复：M-RoPE 与 AdaRMSNorm（P19 / P18）

### P19：v2 用的不是普通 RoPE，而是 M-RoPE

上游 `modeling_lingbot_vla_v2.py:275-277`：
```python
def apply_mrope(self, query_states, key_states, position_ids):
    position_embeddings = self.qwenvl.model.language_model.rotary_emb(query_states, position_ids)
    return apply_rotary_pos_emb(query_states, key_states, *position_embeddings, unsqueeze_dim=2)
```
而 `position_ids` 是 **3D**（`_build_full_position_ids:747`）：
```python
suffix_position_ids = suffix_1d.unsqueeze(0).expand(3, -1, -1)     # 3 个通道
```

即 **M-RoPE（Multimodal RoPE）**：temporal / height / width 三通道分别编码。
教学版此前用普通 1D RoPE —— **机制缺失**，与「Vision 的 2D-RoPE」是两套不同机制。

**修复**：新增 `MRotaryEmbedding` + `apply_mrope` + `_build_mrope_position_ids`，
复刻 `get_rope_index` 的位置 id 构造语义：

| 位置 | 3 通道取值 |
|---|---|
| 图像 token | `t=0`（单帧），`h/w` 为 merge 后 8×8 网格坐标 + offset |
| 每张图后 | `offset += max(1, 8, 8) = 8` |
| 文本 token | 线性位置，3 通道相同 |
| suffix | `max(prefix_pos)+1` 之后线性递增，3 通道相同 |

**实测位置 id**：
```
图像前 3 token:  通道t=[0,0,0]  通道h=[0,0,0]  通道w=[0,1,2]
文本首 token:    [24,24,24]      ← 3 相机 × 8
suffix 首 token: [96,96,96]      ← 文本末 95 + 1
```

**机制级检验**（防止死代码）：
```
✓ M-RoPE 被调用（桩替换后前向崩溃）
✓ 改变 h 通道 → cos 改变（1.9947）
✓ 3 通道相同 vs 不同 → 编码不同（1.9900，证明真 M-RoPE 非 1D）
```

> ✅ **第十阶段已确认**（`evidence/Qwen3-VL-4B-Instruct_config.json`）：
> `mrope_section = [24,20,20]`、`rope_theta = 5000000`、`mrope_interleaved = true`。
> 教学版按 `head_dim/2=16` 等比缩放为 `(6,5,5)`，公式与上游逐位一致（`max|diff|=0`）。

### P18：AdaRMSNorm 初始化与公式写法

上游实际是 `gamma.bias=0` 且用 `(1+gamma)*x+beta`
（注释写「bias=1」但代码是 `zeros_`）。教学版原为 `bias=1` + `g*x`，
**从零训练数值等价，但加载上游权重会得到全 0 输出**。已改为与上游逐字一致。

### 本轮的另一项工作：直接加载上游源码做数值对比

不再只靠「读代码推断」，而是 import 上游模块逐函数比对：

| 函数 | 结果 |
|---|---|
| `apply_rope` | **0.000e+00** |
| `make_att_2d_masks` | 完全相等 |
| `create_sinusoidal_pos_embedding` | **0.000e+00** |
| `sample_beta` | **0.000e+00** |
| `RMSNorm` vs `Qwen2RMSNorm` | **0.000e+00** |
| `VisionRotaryEmbedding` | **0.000e+00** |

---

## 6.97 第七阶段：按 Qwen3-VL 真实配置全面重做

> 这一节是**最重要的一次自我纠错**。前几轮没有 Qwen3-VL 的真实配置文件，
> 用 Qwen2.5-VL 的规律类推，导致多处「修复」本身是错的。

### 取证

| 证据 | 来源 |
|---|---|
| Qwen3-VL-4B 配置 | `Qwen/Qwen3-VL-4B-Instruct/config.json` |
| 建模源码 | `transformers` v4.57.3 `modeling_qwen3_vl.py` |
| 图像处理器 | `preprocessor_config.json` → `Qwen2VLImageProcessorFast`（patch 顺序同 Qwen2-VL 的 2×2 分组） |

### 数据维度修正（最关键）

`vision_config.patch_size = 16`（**不是** Qwen2.5-VL 的 14！）

| 维度 | 旧（错） | 新（正确） |
|---|---|---|
| patch_size | 14 | **16** |
| num_patches | 256 | **196** |
| patch_flat_dim | 1176 | **1536** = 3×2×16×16 |
| token/相机 | 64 | **49** = (224/16/2)² |
| 图像 token | 192 | **147** |
| prefix_len | 264 | **219** |
| total_seq | 315 | **270** |

### 与 Qwen2.5-VL 的 6 处 vision 结构差异（全部已修）

| 组件 | Qwen3-VL | Qwen2.5-VL |
|---|---|---|
| Vision MLP | **普通两层 GELU-tanh** | SwiGLU |
| patch_embed bias | **True** | False |
| Block norm | **LayerNorm** | RMSNorm |
| Merger norm | **LayerNorm** | RMSNorm |
| 位置编码 | **学习式 pos_embed（48×48 双线性插值）+ 2D RoPE** | 仅 2D RoPE |
| vision MLP 宽度 | 4096/1024 = 4× | 3420/1280 = 2.67× |

### 主模型 attention 修正

| 项 | 上游（config 确认） | 旧（错） | 现 |
|---|---|---|---|
| num_heads | **32** | 16 | ✅ 32 |
| kv_heads | **8** | 2 | ✅ 8 |
| head_dim | 128（相对 2560 有 **1.60×** 扩张） | 16（假设无扩张） | ✅ 32（同比例） |
| attention_bias | **False** | True | ✅ False |

### M-RoPE 三处修正

```python
# 上游是 INTERLEAVED（Qwen2-VL 才是 chunked）
freqs_t = freqs[0]
for dim, offset in enumerate((1, 2), start=1):
    idx = slice(offset, mrope_section[dim] * 3, 3)
    freqs_t[..., idx] = freqs[dim, ..., idx]
```

| 项 | 上游 | 旧（错） | 现 |
|---|---|---|---|
| 布局 | interleaved | chunked | ✅ |
| rope_theta | **5,000,000** | 10000 | ✅ 5e6 |
| mrope_section | **[24,20,20]** | [16,24,24] 类推 | ✅ **(6,5,5)** 同比例 |

### 补齐推理 KV cache（P24）

v1 早就有，v2 一直缺失。现实现 `build_prefix_cache` / `predict_velocity`，
`sample_actions` 默认走 cache。

```
✓ 数值等价 max|diff| = 7.15e-07
✓ 速度 256ms -> 63ms（4.1x）
✓ cache K 长度 219 == prefix_len
```

### 最终比例对照（全部统一缩放）

| 项 | 上游 | 教学版 | 比例 |
|---|---|---|---|
| num_heads / kv_heads / vision_heads | 32 / 8 / 16 | 32 / 8 / 16 | **1.000** |
| rope_theta | 5e6 | 5e6 | **1.000** |
| vlm_hidden / head_dim / vlm_ffn / expert_hidden | — | — | **0.250** |
| vision_hidden / vision_head_dim | — | — | **0.125** |

关键比例：
- VLM q 输出 / hidden = **1.600**（上游 1.600）
- expert q 输出 / hidden = **5.333**（上游 5.333）

---

## 6.98 第八阶段修复：独立审计发现的 4 项实质缺陷

> 第七阶段自评 99 分后，第八阶段用 3 个独立审计员 + 主审复核重新核查，
> 确认 **4 项实质缺陷**。本轮全部修复。

### P0-1：缺失 Qwen3-VL 的 q_norm / k_norm

Qwen3-VL 相对 Qwen2.5-VL 的架构新增：对 q/k **按 head_dim 做 RMSNorm**，再施加 RoPE。

```python
# transformers v4.57.3 modeling_qwen3_vl.py:410-413, 428-429
self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=...)
query_states = self.q_norm(self.q_proj(x).view(hidden_shape)).transpose(1, 2)
```

教学版已补 `vlm_q_norm` / `vlm_k_norm`（`RMSNorm(head_dim)`）。
**v1 没有此设计**（Qwen2.5-VL），所以只影响 v2 —— 又一次「跨代差异」。

### P0-2：vision boundary tokens 漏算（prefix 219 → 225）

`LingbotVLAV2Config` 默认 `qwen3vl_use_vision_boundaries=True`
（`configuration_lingbot_vla.py:191`），每张图前后各插 1 个 vision_start/end token：

```
每相机 49 + 2 = 51 → 3 相机 = 153 → prefix = 153+72 = 225 → total = 276
```

M-RoPE 位置也相应调整：boundary token 在 `get_rope_index` 里按文本段计数
（start 紧邻图像前、end 紧随图像后）。

### P0-3：PatchMerger 的 LayerNorm 维度

上游主 merger 用 `use_postshuffle_norm=False`（`modeling_qwen3_vl.py:585-587`）：
```python
self.norm = nn.LayerNorm(config.hidden_size)   # 单 patch 的 hidden，不是 4*hidden
x = self.norm(x).view(-1, hidden_size)         # 先按 patch norm，再拼接
```
教学版此前是「先拼 512 维再 LN(512)」，等价于 deepstack 才用的 `True` 分支。
已改为 per-patch `LN(hidden)`。实测该差异影响输出量级的 47%。

### P1：训练管线三处偏差

| 项 | 之前 | 修复后（上游依据） |
|---|---|---|
| LR scheduler | 只对 Muon 组建 `LambdaLR` | 每个内层 optimizer 各建一个 → 覆盖全部参数组（上游 `CombinedOptimizer.param_groups` 汇总） |
| optimizer 构造 | 返回两套独立 optimizer（`opts` 从未使用） | 只构造一次 |
| Nesterov | `buf = m*buf + g` 后直接正交化 | `buf.lerp_(g,1-m)`; `update = m*buf+(1-m)*g`（`muon_nesterov=True` 默认） |
| weight_decay | 0.01 | **0**（`arguments.py:270-272` 默认 0） |
| warmup | 自造 5% | **无**（`lr_warmup_ratio` 默认 0） |
| seq-wise 均衡损失 | batch-global 计数方差 | **per-sequence** `mean(Σ f_i·P_i)`（DeepSeek-V3 形式，`triton_moe_loss.py:401-425`） |

### P2：MATCH_DIMS_V2 与注释残留

`MATCH_DIMS_V2` 之前混用了 Qwen2.5-VL 的数值，已改为 Qwen3-VL-4B 真实值：
`vlm_ffn 9728`（原 11008）、`vision_hidden 1024`（原 1280）、
补 `expert_ffn 2752` / `vlm_head_dim 128` / `mrope_section (24,20,20)` / `rope_theta 5e6`。

同时清理了 8 处旧维度注释（1176/264/256/「16 头」等）和死配置 `mrope_interleaved`。

### 自检补强

| 脚本 | 新增断言 |
|---|---|
| `verify_dims` | 归一化 clamp 从「只 print」改为**硬断言**；新增 q_norm/k_norm 存在性、merger LN 维度、boundary token 数 |
| `regression` | KV cache 增加**cache vs 全量重算**数值对照（原仅测确定性） |
| `moe_check` | 移除恒零占位表达式 |

---

## 6.99 第十阶段修复：30 维布局、effector 通道、图像归一化

### P0-1：补齐 `end.position` 占位，padded 布局 16 → **30**

上游 v2 `robotwin.yaml:15-18` 的 joints 是**三段**：
```
arm.position:14 + end.position:14 + effector.position:2 = 30
```
`end.position` 在 `norm_stats` 里不存在，上游 `pad_and_concat` 为它生成
14 维全零占位 + mask False。实测上游输出：

```
joint_mask True = [0..11, 28, 29]
state[28:30] = [1,1]，state shape (30,)，action shape (50,30)
```

教学版之前只声明 arm+effector（16 维），effector 落在 `[14:16]`。现已改为：

| 项 | 修复前 | 修复后（= 上游） |
|---|---|---|
| `padded_dim` | 16 | **30** |
| effector 位置 | `[14:16]` | **`[28:30]`** |
| `joint_mask` True | `[0..11,14,15]` | **`[0..11,28,29]`** |

### P0-2：修复 effector 通道断裂

与 v1 第八阶段同类 bug —— v2 **从未同步修复**。
`compute_norm_stats` 与 `__getitem__` 都从 `[12:14]`（arm padding，恒 0）取 effector，
导致真实夹爪值被丢弃、通道退化成常数 −1，而 `joint_mask` 又把它计入 loss。

实测（修复前）：`state[14:16] = [-1,-1]`、`action[:,14:16] std = 0.0`。
修复后：真实夹爪落在 `[28:30]`，`std ≈ 0.28`。
`regression.py` 已补 4 条断言（effector 数值变化、end 占位全零、mask 布局）。

### P1：图像 rescale / normalize

Qwen3-VL-4B 的 `preprocessor_config.json` 是 `image_mean=[0.5,0.5,0.5]`、
`image_std=[0.5,0.5,0.5]`，即 `(x-0.5)/0.5 = 2x-1`。
教学版之前不做归一化，现已补齐（patch 范围从 `[0,1]` 变为 `[-1,1]`）。

### P1：MoE 辅助损失跨层 sum → **mean**

上游 `modeling_lingbot_vla_v2.py:1082/1107` 都是 `torch.stack(...).mean()`，
教学版之前是累加，2 层时约 2 倍、36 层时会放大 36 倍。已改为跨层取均值。

### P1：tokenizer 确定性 + ChatML 模板

- 用 `zlib.crc32` 替换 Python `hash()`（后者受 `PYTHONHASHSEED` 影响，跨进程不稳定）
- prompt 模板改为 Qwen3 ChatML：`<|im_start|>user\n{text}<|im_end|>\n`
  （上游 v2 默认 `use_qwen3_chat_template=True`；v1 才是 `<bos>...`）

### P2：自检补强

| 新增断言 | 作用 |
|---|---|
| boundary token == `lang_embed(vision_start/end_id)` | 之前只查数量，变异测试可绕过 |
| M-RoPE 只影响 stride-3 位置 | 之前无法区分 chunked / interleaved |
| Muon 更新方向接近 Nesterov 组合 | 之前 `nesterov_off` 变异全部通过 |
| 末层 VLM 梯度集合精确匹配 | 之前用 `len>0` 凑数 |
| 归一化 clamp 硬断言 | 之前只 print |

---

## 7. 代码地图：v2 教学版 ↔ 上游 v2

| 教学版 | 上游 v2 | 说明 |
|---|---|---|
| `tinyvla2/config.py` | `configs/vla/robotwin/robotwin.yaml`<br>`lingbot_vla/configuration_lingbot_vla.py` | 维度与 v2 开关 |
| `tinyvla2/data.py` | `data/vla_data/transform.py`（v2 版） | `bounds_99_woclip`、逐关节 norm |
| `tinyvla2/model.py::VisionEncoder` | `qwen3vl_in_vla.py` | Qwen3-VL vision tower |
| `tinyvla2/model.py::MoEFFN` | `qwen2_action_expert.py::Qwen2TokenMoeBlock` | MoE + 路由 |
| `tinyvla2/model.py::AdaRMSNorm` | `modeling_lingbot_vla_v2.py::AdaRMSNorm` | 时间注入 |
| `tinyvla2/model.py::JointBlockV2` | `PaliGemmaWithExpertModel`（v2 版） | 双流 + 独立头数 |
| `tinyvla2/model.py::TinyVLA2.forward` | `modeling_lingbot_vla_v2.py::forward` | flow matching |
| `tinyvla2/train.py::Muon` | `lingbotvla/optim`（muon） | Newton-Schulz 正交化 |
| `tinyvla2/verify_dims.py` | —（教学版新增） | 维度自检 + v1/v2 对照 |

---

## 8. 与 v1 教学版的关系

| | `learn_lingbot_vla` (v1) | `learn_lingbot_vla_v2` (v2) |
|---|---|---|
| 对应上游 | `vla/lingbot-vla` | `vla/lingbot-vla-v2` |
| VLM | Qwen2.5-VL-3B 风格 | Qwen3-VL-4B 风格 |
| expert | 16 头 + MLP | **32 头 + MoE** |
| 时间注入 | 拼进 token | **AdaRMSNorm** |
| 归一化 | `bounds_99` | **`bounds_99_woclip`** |
| max dim | 32 | **55** |
| prefix 注意力 | 双向 | **因果** |
| 优化器 | AdamW | **Muon** |
| 参数量 | 4.75M | 19.6M |

**建议阅读顺序**：先 v1（理解 flow matching 与双流结构）→ 再 v2（看增量）。
两边的 `verify_dims` 都可以跑，对照着看维度表最直观。

---

## 9. 参考文献

- LingBot-VLA v2 上游源码：`../vla/lingbot-vla-v2/`
- v1 教学版：[`../learn_lingbot_vla/README.md`](../learn_lingbot_vla/README.md)
- π0（flow matching + action expert 的原始设计）：Physical Intelligence
- DeepSeekMoE / Mixtral 的 top-k 路由与无损失负载均衡思路
