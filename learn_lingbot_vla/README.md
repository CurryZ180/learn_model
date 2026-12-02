# 从零读懂 LingBot-VLA 训练流程（CPU 可跑通版）

> 面向「读完论文和代码，但没跑过」的人。目标不是复现 4B 模型，而是
> **在一台没有 GPU 的笔记本上，把整条训练链路的每一环都跑通、每一个维度都讲清**。

---

## 0. 先回答三个最常被问的问题

**Q1：我没有 8 张 A100，能学吗？**
能。训练流程的正确性与模型大小无关。本教学版用 4.0M 参数的「同构缩小版」，
在 CPU 上 ~1.2 秒/步，几分钟就能看到 loss 下降。**维度与上游完全一致**（见第 3 节）。

**Q2：为什么要缩小模型，不能直接用 4B？**
4B 模型光是加载就需要 ~8GB（bf16），前向一次要几十 GB 显存。CPU 上单步要几分钟，
且无法验证你对流程的理解——你只会看到它卡住。缩小到 4.0M 后，**结构一一对应**，
但能在 CPU 上迭代，学习效率更高。

**Q3：这个教学版和真代码差在哪？**
只差三样：① 模型宽度/层数（可配置）② 数据源（用合成数据替代 LeRobot 视频解码）
③ 去掉了 FSDP/分布式/深度对齐分支。**flow matching 数学、双流结构、注意力掩码、
维度契约全部 1:1 对应。**

---

## 1. 上游训练流程全景

从 `train.sh` 进去，真实链路是这样的：

```
bash train.sh tasks/vla/train_lingbotvla.py configs/vla/robotwin_load20000h.yaml
  └─ torchrun（多卡启动）
       └─ tasks/vla/train_lingbotvla.py::main()
            ├─ build_foundation_model()      → FlowMatching（VLM + action expert）
            ├─ build_processor()             → Qwen2.5-VL tokenizer + image_processor
            ├─ VLADataset(...)               → LeRobot 数据 + FeatureTransform
            ├─ build_dataloader()            → micro_batch / 梯度累积
            ├─ build_optimizer()             → ViT 与其余参数分组不同 lr
            ├─ build_lr_scheduler()          → constant + warmup
            └─ for step in range(max_steps):
                   loss, vla_loss, depth_loss = model(**micro_batch)
                   loss = loss / len(micro_batches)   # 梯度累积
                   loss.backward()
                   clip_grad_norm_()
                   optimizer.step(); lr_scheduler.step(); zero_grad()
                   writer.add_scalar(...) + loss.jsonl
                   if step % save_steps == 0: 存 DCP checkpoint
```

**三个容易忽略的点**（上游真实实现）：

1. `loss = loss / len(micro_batches)` 在 **backward 之前** 做，否则梯度累积会重复缩放。
2. `enable_resume: true` 会扫描 `output/checkpoints/global_step_*`，**自动续训**，
   并恢复 `torch_rng_state` 与 dataloader 状态。
3. `train.sh` 里的 `NPROC_PER_NODE` 是从 `nvidia-smi -L | wc -l` 数出来的，
   没有 GPU 时这个数是 0，所以原始脚本**在无 GPU 机器上直接跑会失败**——
   这也是一开始就该放弃"直接在笔记本跑原版"的原因。

---

## 2. 核心原理：flow matching 到底在学什么

这是整篇论文最核心的 5 行代码，在
`lingbotvla/models/vla/pi0/modeling_lingbot_vla.py:1688-1695`：

```python
noise = torch.randn(actions.shape)              # ε ~ N(0, 1)
time  = self.sample_time(bsize)                 # t ~ Beta(1.5, 1.0)，再映射到 [0.001, 1]
x_t   = time[:,None,None] * noise + (1 - time[:,None,None]) * actions
u_t   = noise - actions                         # ← 监督目标：这条直线路径的速度
v_t   = self.action_out_proj(expert_out[:, -n_action_steps:])
loss  = F.l1_loss(u_t, v_t)                     # robotwin 用 L1_fm
```

### 2.1 直觉

想象动作空间。我们人为规定一条**从噪声到真实动作的直线路径**：

- `t=1` 时在纯噪声端，`t=0` 时在真实动作端
- `x_t` 是这条路径上 `t` 时刻的位置
- `u_t = noise - actions` 是**这条路的方向和速度**（常量！因为路径是直线）

模型 `v_t` 要预测的，就是这个速度。训练好之后，从 `x_1 = noise` 出发，
用 Euler 法沿 `v_t` 积分回去，就得到动作：
`x ← x + dt·v_t`，重复 10 次（`num_steps=10`），见 `sample_actions()`。

### 2.2 为什么用 Beta(1.5, 1.0) 采样 t

```python
def sample_time(self, bsize, device):
    time_beta = sample_beta(1.5, 1.0, bsize, device)
    return (time_beta * 0.999 + 0.001).to(dtype=torch.float32)
```

Beta(1.5, 1.0) 的均值是 `1.5/2.5 = 0.6`，**偏向取较大的 t**。
含义：更多在「接近纯噪声」的区间训练。因为推理时是从纯噪声起步的，
最难的部分在那里，所以训练要覆盖得更密。

（教学版完整保留了这个采样，见 `tinyvla/model.py::sample_time`。）

---

## 3. 维度契约 —— 本文档最重要的表

**这张表就是「原理和数据维度都一样」的具体含义。** 教学版全部与之对齐，
并用 `python -m tinyvla.verify_dims` 自动校验。

### 3.1 数据维度

| 项 | 值 | 来源 |
|---|---|---|
| 图像尺寸 | 224 × 224 | `resize_imgs_with_padding` |
| patch size | 14 | `vision_config.patch_size` |
| spatial merge | 2 | `vision_config.spatial_merge_size` |
| temporal_patch_size | 2 | `vision_config.temporal_patch_size` |
| 每相机 patch 数 | 16² = 256 | 224/14 = 16 |
| **每个 patch 展平维度** | **1176** | 3 通道 × 2 时间 × 14 × 14 |
| **每相机 token 数** | **64** | 256 / (2²) = 64 |
| 相机数 | 3 | top / wrist_left / wrist_right |
| **视觉 token 总数** | **192** | 3 × 64 |
| 语言 token | 72 | `tokenizer_max_length` |
| **prefix 长度** | **264** | 192 + 72 |
| chunk_size | 50 | 一次预测 50 步动作 |
| **suffix 长度** | **51** | 1 (state) + 50 (action) |
| **序列总长** | **315** | 264 + 51 |
| max_state_dim | 75 | 不足补零（yaml 覆盖值，非 argument 默认 32） |
| max_action_dim | 75 | 不足补零（yaml 覆盖值，非 argument 默认 32） |
| 关节声明维度 | arm.position:14, effector.position:2 | `robotwin_load20000h.yaml` joints |
| 数据实际维度 | arm 12, effector 2 | `assets/norm_stats/robotwin_50.json` |
| 拼接后向量长度 | **16** | arm 补到 14 + effector 2 |
| **joint_mask 为 True** | **14** | 只有真实数据位（arm 的 [12:14] 是 padding） |
| 去噪步数 | 10 | `num_steps` |

> **`64` 和 `1176` 这两个数字值得记**：
> - `1176 = 3 × 2 × 14 × 14`，是 image_processor 输出每个 patch 的展平维度。
>   **模型吃进去的不是原始图像，而是 patch 序列 `(n_cam, 256, 1176)`。**
>   很多人以为喂的是 (3,224,224) 的图，这是第一步就容易搞错的地方。
> - `64 = 256 / 4`，是 2×2 spatial merge 后每相机产出的 token 数。
>   上游注释里反复出现的 `768+48`、`llm_image_token_size**2` 都源于此。

### 3.2 各张量的形状

| 张量 | 形状 | 含义 |
|---|---|---|
| `images` | **(B, 3, 256, 1176)** | patch 序列，**不是原始图像** |
| `img_masks` | (B, 3) | 相机是否有效（缺相机时 False） |
| `state` | (B, 75) | 16 拼接维 + 59 padding |
| `actions` | (B, 50, 75) | chunk × (16 拼接维 + 59 padding) |
| `lang_tokens` | (B, 72) | 指令 token |
| `lang_masks` | (B, 72) | padding 为 False |
| `joint_mask` | (B, 75) | 中间**带空洞**：`[T×12, F×2, T×2, F×59]` |
| `x_t` / `u_t` / `v_t` | (B, 50, 75) | 带噪动作 / 目标速度 / 预测速度 |
| `loss` | (B, 50, 75) → mean | 逐元素 L1（只在 joint_mask 的真实 14 维上取平均） |

### 3.3 双流结构（这两个宽度**故意不同**）

| 流 | 输入 | hidden | 层数 |
|---|---|---|---|
| VLM | 图像 192 + 语言 72 = 264 | 上游 2048 / 教学 256 | 上游 36 / 教学 2 |
| Expert | state 1 + action 50 = 51 | 上游 768 / 教学 192 | 上游 36 / 教学 2 |

**关键理解**：两路 hidden 不同（2048 vs 768），为什么能拼在一起做联合注意力？

因为拼接的不是 hidden，而是 **`num_heads × head_dim`**，两边都是 `16 × 128 = 2048`。
（注意：**这是 v1 的性质**。v2 把 expert 的 attention 拆成独立的 32 头后，
这个等式不再成立，改为靠显式投影对齐——详见 `learn_lingbot_vla_v2`。）
各自独立的 q/k/v 投影负责把不同宽度映射到同一注意力空间：

```python
# modeling_pi0.py:1697-1712（双流共享注意力）
query_states = torch.cat(query_states, dim=1)   # 序列维拼接
key_states   = torch.cat(key_states,   dim=1)
value_states = torch.cat(value_states, dim=1)
att_output   = self.attention_interface(q, k, v, attention_mask)
```

然后按序列长度切回来，各自做 o_proj + 残差 + FFN。
教学版 `tinyvla/model.py::JointBlock.forward` 是这段的逐行对应。

### 3.4 注意力掩码

`make_att_2d_masks()` 用 `cumsum[j] <= cumsum[i]` 的规则生成掩码。
suffix 里只把前 2 个位置（state token、第一个 action token）标为 1，其余为 0，结果是：

```
     P0 P1 P2 P3 | state a0 a1 a2 a3
 P0   1  1  1  1 |  .    .  .  .  .
 P1   1  1  1  1 |  .    .  .  .  .
 P2   1  1  1  1 |  .    .  .  .  .
 P3   1  1  1  1 |  .    .  .  .  .
state 1  1  1  1 |  1    .  .  .  .
 a0   1  1  1  1 |  1    1  1  1  1
 a1   1  1  1  1 |  1    1  1  1  1
 a2   1  1  1  1 |  1    1  1  1  1
 a3   1  1  1  1 |  1    1  1  1  1
```

三条语义：
1. prefix（图像+语言）**双向**可见 —— 所以 `att_masks` 全 0
2. prefix **看不到** suffix —— 视觉/语言不能被动作信息污染
3. action token **互相双向**可见 —— 因为 50 步动作是作为整体一起生成的，需要内部协调

---

## 4. 数据流水线

上游 `FeatureTransform.apply()` 的 7 步（`vla_data/utils.py:362-407`）：

```
LeRobot 原始 item
  ├─ 1) convert_features     原始键名 → 统一键名（robotwin.yaml 那套映射）
  ├─ 2) action -= state      可选（robotwin 里是 False）
  ├─ 3) normalizer.normalize  bounds_99: (x-q01)/(q99-q01)*2-1 → [-1,1]
  ├─ 4) pad_and_concat       各关节补到 joints_max_dim 后拼接
  ├─ 5) prepare_state/action 补到 max_state_dim=75 / max_action_dim=75
  ├─ 6) prepare_images       resize_with_pad → 224×224
  └─ 7) prepare_language     tokenize，前面加 <bos>，补到 72
```

归一化有三种，**别搞混**（上游 `robotwin` 用 `bounds_99`，`real` 用 `meanstd`）：

```python
bounds_99 : (x - q01) / (q99 - q01 + 1e-6) * 2 - 1     # 鲁棒，抗离群点
meanstd   : (x - mean) / (std + 1e-6)                   # 标准
minmax    : (x - min) / (max - min + 1e-6) * 2 - 1      # 对离群点敏感
```

教学版 `tinyvla/data.py::Normalizer` 逐字复刻了这三种的正反变换。

---

## 5. 损失归约：别让 padding 骗了你

`LingBotVLA.forward`（`modeling_lingbot_vla.py:1424-1435`）里：

```python
if joint_mask is not None:
    losses = losses[joint_mask.unsqueeze(1).expand(-1, losses.size(1), -1)]
else:
    losses = losses[:, :, :self.config.action_dim]
loss_vla = losses.mean()
```

**只在真实动作维度上取平均**。如果忘了这一步、对完整 32 维求均值，
那 18 个 padding 维恒为 0、loss 恒为 0，会把整体 loss 稀释到只有真实值的
`14/32 ≈ 44%`——看起来"收敛得很好"，实际模型什么都没学到。

教学版 `tinyvla/train.py::compute_loss` 保留了这个掩码逻辑。

---

## 6. 怎么跑

```bash
# 环境（已在本机创建好 lingbot-debug）
conda activate lingbot-debug        # torch 2.8.0+cpu, transformers 4.51.3

cd learn_model/learn_lingbot_vla

# ① 维度自检（几秒，不训练）—— 先跑这个确认理解正确
python -m tinyvla.verify_dims

# ② 短跑冒烟（约 1 分钟）
python -m tinyvla.train --steps 30 --log-every 10 --out runs/smoke

# ③ 正式训练（约 15 分钟，loss 从 ~1.0 降到 ~0.5 并继续下降）
python -m tinyvla.train --steps 1200 --lr 3e-3 --log-every 100 --out runs/long
```

输出：`runs/<name>/` 下有 `loss.jsonl`、`summary.json`、`norm_stats.json`、`tinyvla.pt`。

---

## 7. 我在复刻过程中踩的坑（**这部分比代码本身更有价值**）

复刻不是抄一遍维度就能跑通的。以下是实测真实遇到的：

### 坑 1：`state_proj` 少了 unsqueeze

```python
# 错：state (B,32) → state_proj → (B,E)，与 action 的 (B,50,E) 无法 cat
state_emb = self.state_proj(state)
# 对：上游是 state_emb[:, None]，即 (B,1,E)
state_emb = self.state_proj(state).unsqueeze(1)
```
上游写的是 `torch.cat([state_emb[:, None], action_time_emb], dim=1)`，
`[:, None]` 这个细节极易漏掉。

### 坑 2：GQA 需要 `enable_gqa`

PyTorch 的 `scaled_dot_product_attention` 默认要求 q/k/v 头数相同。
上游是 16 个 q 头、2 个 kv 头（GQA），必须显式传 `enable_gqa=True`，
否则报 `size of tensor a (16) must match tensor of size b (2)`。

### 坑 3：我曾把一个「正常现象」误判成 bug（**这条最值得读**）

这是我复刻过程中**唯一一次判断错误**，保留下来作为教训。

**当时的错误推理**：`embed_suffix` 把 `[action_emb, time_emb]` 拼接后过 MLP，
其中 `time_emb` 对 50 个位置完全相同。我测了未训练网络的中间统计量：

```python
suffix, _, _ = model.embed_suffix(state, x_t, t)
x_t[0].std(dim=0).mean()        # 0.4947   ← 输入的逐位置差异
suffix[0, 1:].std(dim=0).mean() # 0.0346   ← 输出的逐位置差异，掉了 93%！
```

据此我断定"逐位置信息被抹平了"，并加了一条残差来"修复"：

```python
action_time_emb = action_time_emb + action_emb     # ← 这是我错加的
```

**为什么错了**：
1. 那个 0.035 是**未训练网络随机初始化**的自然结果，不代表信息丢失。
   未训练的线性层本来就会压缩方差。
2. 训练后网络会**自己学会**放大逐位置信号——实测同一网络训练 150 步后，
   suffix 的逐位置 std 从 0.035 长到 **4.94**（放大 140 倍）。
3. 忠实复现上游写法（不加任何 hack），训练完全正常：400 步 loss 从 0.97 降到 0.48。
4. 更关键的是：**上游 v1 和 v2 的 `embed_suffix` 都没有这条残差**
   （见 `modeling_lingbot_vla.py:1151-1154`、`modeling_lingbot_vla_v2.py`），
   我加上它反而是让教学版偏离了论文代码。

**最终的修正**：已把这条残差**删掉**，恢复上游原样。

**教训（比结论更重要）**：
> 判断"实现是否有 bug"，必须看**训练后的行为**（loss 能否下降、采样是否合理），
> 不能看**未训练网络的中间统计量**。随机初始化下的任何方差/范数变化都不能作为证据。

正确的验证方法是坑 4 说的三级判据：固定 noise + 固定 time，看 loss 能否降下来。

### 坑 4：别拿随机 noise 做"能否过拟合"的判据

一开始我用「同一 batch 反复训练」验证实现，loss 卡在 0.8 就以为有 bug。
其实这是**误判**：`u_t = noise - actions` 中 noise 每次重新采样，
模型学的是**条件分布的期望速度场**，不是精确的 `u_t`，所以不可能到 0。

正确的判据是**固定 noise 和 time**：此时目标变成确定值，loss 必须能降下来。
实测（`python -m tinyvla.overfit_check`，400 步，可复现）：

| 条件 | 损失 | 说明 |
|---|---|---|
| L1 固定 noise + 固定 t | **0.028** | 目标确定 → 必须能降到这里 |
| L2 随机 noise，固定 t | 0.231 | 需从 x_t 反解 |
| L3 随机 noise + 随机 t | 0.184 | 真实训练条件 |

> L3/L1 = **6.6x**，判为通过。

**L1 的完整收敛轨迹**（4 样本、lr=3e-3）：

```
step   0 → 0.947
step 100 → 0.857
step 200 → 0.390
step 300 → 0.069
step 400 → 0.032   ← 到这里才算收敛
```

⚠️ 只跑 100~150 步会看到 L1 还在 0.5 左右，容易**误判成"有 bug"**。
我第一次就是这么误判的。**判据要给足步数**。

**判据用「L3 / L1 的比值」而不是绝对值**，因为绝对值会随 batch 大小、数据集
难度漂移，但「L1 结构性地比 L3 收敛得好得多」这个关系是稳定的。
实测比值 **7.5x**，判为通过。

> 方法论：**单个 loss 数字会骗人**。要看 ①三级判据的比值 ②与朴素基线的对比
> ③训练后（而非训练前）的行为，才能判断实现对不对。

### 坑 5：CPU 线程过度订阅让训练慢 6 倍

20 核机器上 torch 默认开会话线程，多个任务并行时 load average 冲到 **29.5**
（远超 20 核），单步时间从 0.9s 劣化到 **6.3s**。

```python
torch.set_num_threads(8)   # 显式限制，见 config.limit_threads()
```
限制到 8 线程后 load 降到 8.5，单步恢复到 0.9~1.2s。
**排查方法**：`uptime` 看 load 是否远超核数；`htop` 看是否 CPU 打满但吞吐没上去。

---

## 8. 一个诚实的说明：训练 loss 下降 ≠ 采样一定好

必须讲清楚这个教学版**没做到的**地方，否则会误导你。

实测修复后 600 步（`python -m tinyvla.train --steps 600`）：

| 指标 | 值 |
|---|---|
| 起始 loss | 1.05 |
| 600 步后 loss | **0.254** |
| 采样动作 MAE（仅真实 14 维） | **0.281** |

与基线对比（同一批数据，归一化空间）：

| 方法 | 动作 MAE |
|---|---|
| TinyVLA（600 步） | 0.281 |
| 朴素基线：恒输出 state | 0.098 |
| 恒输出 0 | 0.588 |
| 随机噪声 | 0.957 |

模型明显优于"恒输出 0"和"随机噪声"，但**不如"恒输出 state"这个强基线**。
原因是教学版数据设计成 `action[t] = state + t·delta(state)`，
第 0 步动作几乎就等于 state，所以"直接输出 state"这件事本身就等价于
猜中了轨迹起点。这说明模型还有提升空间，主要受限于两点：

1. **数据太"确定"**：每个 state 只对应一条轨迹，但训练时 noise 是逐元素独立
   随机的。flow matching 学的是**条件期望速度场** `E[noise-a | x_t,t]`，
   噪声完全不可预测时，这个期望会把轨迹细节平均掉。
2. **模型容量**：4.0M 参数、2 层，要同时学会「从 state 推断 a」+「从 x_t 反解
   noise」两件事，600 步还不够。

**所以这个教学版的定位是：让你把「数据 → 模型 → 损失 → 反传 → 采样」整条链路
跑通、把每个维度和每处数学看清**，而不是产出一个能用的策略。
要做能用的策略，需要真实数据 + 大模型 + GPU。

这个局限本身也有价值：它让你亲眼看到 **flow matching 里「训练目标」和
「最终采样质量」是两件不同的事**——这是读论文时最容易忽略的一点。

> 如果想看 v2 的三个改进（MoE / AdaRMSNorm / woclip）带来多少提升，
> 见 [`../learn_lingbot_vla_v2/README.md`](../learn_lingbot_vla_v2/README.md)：
> 同样 600 步，v2 的采样 MAE 是 0.177，明显好于 v1 的 0.281。

---

## 8.5 已修正的原理性偏差（对应审计报告 P1/P2）

经逐行对照上游源码，本教学版原先有 2 处**原理性**偏差，已修正：

### P1：图像/语言 embedding 缩放

**原写法**（错）：在 PatchMerger 之后乘 `1/sqrt(vlm_hidden)`。

**问题**：训练实际走的路径 `LingbotVlaPolicy → FlowMatching` 的 `embed_prefix`
（`modeling_lingbot_vla.py:1549-1600`）**没有任何缩放**：

```bash
$ awk 'NR>=1548 && NR<=1600' modeling_lingbot_vla.py | grep 'sqrt'
# (空)
```

那个「除以 sqrt(hidden)」只存在于 `modeling_pi0.py`（PaliGemma 分支），
而且那里在 `embed_prefix` 里又乘回了 `sqrt(hidden)`，**净效果 = 1**：

```python
# modeling_pi0.py:363   图像 / sqrt(hidden)
image_features = image_features / (self.config.text_config.hidden_size ** 0.5)
# modeling_pi0.py:1948  又 × sqrt(hidden)
img_emb = img_emb.to(dtype=dtype) * (img_emb.shape[-1] ** 0.5)
```

只保留除法会让视觉特征被压低，改变跨模态融合的尺度。

**修正**：删除该缩放，与原版一致。

### P2：Vision 内部缺少 2D-RoPE

原版 Vision Transformer 用 **2D 旋转位置编码**（`qwenvl_in_vla.py` 的
`Qwen2_5_VisionRotaryEmbedding` + `rot_pos_emb(grid_thw)`），对 patch 的
**行、列两个方向分别编码**——这是 Qwen-VL 系列理解 2D 图像结构的关键。

**修正**：补上 `VisionRotaryEmbedding`，行/列角交错拼接后应用到 q/k。

> 仍保留的简化：Vision 内部的**窗口注意力 / global-local 混合**
> （`fullatt_block_indexes=[7,15,23,31]`）未复现，已在审计报告中标注为
> 「B 类：不改变整体框架但改变计算实现」。

完整的逐项审计（含证据命令、问题分级、A/B/C/D 分类）见
[`../AUDIT_蚂蚁灵波VLA教学版.md`](../AUDIT_蚂蚁灵波VLA教学版.md)。

---

## 8.6 审计修复：P4 推理 KV cache

上一轮修复了 P1（embedding 缩放）与 P2（2D-RoPE）后，本轮修复 **P4**：
推理流程中原本每步都重算整个 prefix，与原版的 KV cache 优化不符。

### 原版的做法

`modeling_lingbot_vla.py::sample_actions`：

```python
# ① prefix 只前向一次，填 KV cache
_, past_key_values = self.qwenvl_with_expert.forward(
    attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids,
    past_key_values=None, inputs_embeds=[prefix_embs, None],
    use_cache=True, fill_kv_cache=True)

# ② 10 步去噪，每步只前向 51 个 suffix token
while time >= -dt / 2:
    v_t = self.predict_velocity(state, prefix_pad_masks, past_key_values, x_t, time)
    x_t += dt * v_t; time += dt
```

`handle_kv_cache` 的逻辑是：
```python
if fill_kv_cache:  past_key_values[layer_idx] = {"key_states": k, "value_states": v}
else:              k = torch.cat([past_key_values[layer_idx]["key_states"], k], dim=1)
```

### 教学版现在的实现

新增两个方法，可直接观察中间结构：

```python
cache, prefix_pos = model.build_prefix_cache(prefix_embs, prefix_pad, prefix_att)
v_t = model.predict_velocity(state, x_t, time, cache, prefix_pad, prefix_pos)
```

`predict_velocity` 复刻了三个易错细节：

1. **掩码**：suffix 对 prefix **全可见**（不是复用训练时的 cumsum 规则）
   ```python
   prefix_pad_2d = prefix_pad[:, None, :].expand(b, suffix_len, prefix_len)
   full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
   ```
2. **position_ids** 接在 prefix 有效长度**之后**编号，不是从 0 开始
   ```python
   prefix_offsets = torch.sum(prefix_pad, dim=-1)[:, None]
   position_ids = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1
   ```
3. **VLM 侧输入为 None** —— 它的 K/V 来自 cache，不再重算

### 验证结果

| 项 | 值 |
|---|---|
| cache K 形状 | `(4, 264, 2, 128)` = (B, prefix_len, kv_heads, head_dim) |
| 与完整前向的差异 | 相对误差 **2.24e-07**（float32 精度级，数学等价） |
| 加速比 | **2.2 ~ 2.7x** |

设 `use_cache=False` 可退回旧行为，用于数值对照：
```python
a1 = model.sample_actions(..., use_cache=True)    # 原版流程
a2 = model.sample_actions(..., use_cache=False)   # 旧流程
# a1 ≈ a2
```

---

## 8.7 全量回归验证

新增 `tinyvla/regression.py`，覆盖 10 项检查（全部实际运行）：

```bash
python -m tinyvla.regression
```

| 检查 | 内容 |
|---|---|
| 1 语法 | AST 解析所有源文件 |
| 2 导入 | 模块可导入 |
| 3 前向 | 输出形状 `(B,50,32)` |
| 4 Shape | images/state/actions/prefix/suffix/总长/tokens |
| 5 数据流 | vision→prefix→suffix 逐环节 |
| 6 注意力掩码 | 三条语义断言 |
| 7 梯度 | **按双流语义**检查（见下） |
| 8 推理 | cache 与完整前向等价 + 加速 |
| 9 资源 | 峰值内存 < 4GB |
| 10 教学演示 | cache/predict_velocity 可观察 |

### 关于梯度检查的一个重要发现

回归最初断言「所有参数都有梯度」并失败，缺失 9 个。调查后发现**这不是 bug**：

原版 loss 只由 `suffix_out`（expert 路径）算出
（`modeling_lingbot_vla.py:1714, 1732-1735`），`outputs_embeds[0]`（VLM 路径）
**不进入主 loss**。因此**最后一层 VLM 的输出侧残差分支在任何正确实现上都拿不到梯度**。

3 层模型实测验证：

```
layer0: 13/13 个 VLM 参数有梯度
layer1: 13/13 个 VLM 参数有梯度
layer2:  5/13 个 VLM 参数有梯度   ← 仅末层输出侧缺失
```

这是双流架构的固有语义。判据应改为「除末层 VLM 输出侧外全部有梯度，
且非末层 VLM 参数必须全有梯度」，而不是简单要求「全都有」。

> 这个发现本身很有教学价值：**「参数没梯度」不一定意味着实现错了**，
> 可能是架构设计的必然结果。

完整的修复记录见 [`../FIXES_修改追踪记录.md`](../FIXES_修改追踪记录.md)。

---

## 8.9 第三/四阶段复审修复：Vision 位置编码（P2-b / P9 / P10 / P13）

> 这一段记录了一次**真实的翻车与纠正**，比任何成功案例都更值得读。

### 发生了什么

第二阶段我曾宣称「P2 已修复：补上了 2D-RoPE」。
第三阶段用桩替换法独立复审，发现**它是死代码，从未执行过一次**：

```bash
$ grep -c 'self.rotary_emb(' tinyvla/model.py
0        # ← 调用次数为 0
```

`VisionEncoder.forward` 里只有 `for blk in self.blocks: x = blk(x)`，
**从未计算 cos/sin，也从未传给 block**。而当时 `verify_dims` 与
`regression` 全部通过 —— 因为形状完全正确。

铁证：
```python
class Boom(nn.Module):
    def forward(self, *a, **k): raise RuntimeError("ROPE_CALLED")

m.vision.rotary_emb = Boom()
m.vision(x)      # ← 仍然成功返回
```
如果 RoPE 参与计算，这里必然抛异常。它没抛。

### 三处修复

**（1）P2-b：RoPE 真正接入 + 维度修正**

```python
# 修复前（死代码）
for blk in self.blocks:
    x = blk(x)

# 修复后
cos, sin = self._build_vision_rope(side, side, num_patch)
for blk in self.blocks:
    x = blk(x, cos=cos, sin=sin)
```

维度也错了：`VisionRotaryEmbedding(h // num_heads // 2)` = 4，
上游是 `head_dim // 2` = 64。即使接上也会崩溃。

**（2）P10：删除原版没有的 `pos_embed`**

上游 `Qwen2_5_VisionTransformerPretrainedModel.__init__` 完全没有这个参数，
位置信息 **100% 来自 2D-RoPE**。多出来的 `pos_embed` 既非原版机制，
又掩盖了 RoPE 缺失（有无 RoPE 前向都能跑）。

**（3）P9：patch 顺序对齐真实 image processor**

权威依据 `transformers` 库 `Qwen2VLImageProcessor._preprocess`（第 114-125 行）：
```python
patches = patches.reshape(grid_t, temporal, channel,
                          grid_h//merge, merge, patch,
                          grid_w//merge, merge, patch)
patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
```
实测输出为 **2×2 分组** `[0,1,16,17,2,3,18,19,...]`，而教学版原来是行优先。
内部虽自洽，但**无法对接真实 processor**。

配套地，merge 也要改回上游写法（直接取连续 4 个），否则会二次错位。

**（4）P13：`rotary_emb.forward` 也是死代码（本轮新发现）**

`_build_vision_rope` 直接读 `inv_freq`，另用 `rotary_emb_forward()` 复制计算，
导致 `VisionRotaryEmbedding.forward` 从未执行。已改为直接调用模块（同上游）。

### 修复后的验证（全部为独立重算，未用自带脚本）

| 检查 | 结果 |
|---|---|
| RoPE 是否被执行（桩替换） | ✅ 前向崩溃 |
| `inv_freq` 长度 | ✅ 32 = `(head_dim//2)//2` |
| 与上游公式逐位对齐 | ✅ `cos/sin max\|diff\| = 0.00e+00` |
| patch 顺序 vs 真实 processor | ✅ `[0,1,16,17,2,3,18,19]` 完全一致 |
| merge 组是否为 2×2 空间相邻 | ✅ 全部 64 组 |
| **patch 顺序 / merge 分组 / RoPE 坐标三者自洽** | ✅ 完全对应 |
| 全模块死代码扫描 | ✅ 0 个含参模块未调用 |
| 端到端 | ✅ loss `(2,50,32)` |

### 为什么会有这次翻车

**根本原因：回归测试只做形状级检查，不做机制级检查。**

形状级检查能发现「维度写错」，但发现不了「代码存在却从未执行」。
为此新增了 `mechanism_check.py`：

```bash
python -m tinyvla.mechanism_check
```

它用三层手段：
1. **桩替换**：8 个关键模块换成抛异常桩，前向必须崩溃
2. **因果敏感性**：扰动输入语义（打乱 patch、改 time、改 state），输出必须变化
3. **双向交互方向**：验证掩码语义（改 VLM→expert 必变；改 expert→VLM 必须不变）

**教训**：
> 「代码存在」≠「代码被执行」。
> 「Shape 对得上」≠「机制正确」。

---

## 8.10 第五阶段审计修复：FFN 结构与宽度比例（P14 / P16 / P17 / P15）

> 这一节记录的是**前四轮审计全部漏掉**的问题，也是最值得警惕的一类。

### 问题：所有 FFN 都不是 SwiGLU

上游 Qwen2MLP / Qwen2_5_VLMLP / MoE 专家 MLP 的 forward 完全相同：

```python
def forward(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
#                        ^^^^^^^^^^^^^^^^ 门控                    ^^^
# act_fn = SiLU
```

也就是 **SwiGLU**（三门控结构）。教学版此前全部写成：

```python
h = self.down(F.gelu(self.up(x)))     # ❌ 无门控 + GELU
```

影响范围：Vision 每个 block、VLM 每层、Expert 每层、v2 每个 MoE 专家。

**为什么前四轮没发现**：因为**输入输出维度完全一样**
（`hidden → 4*hidden → hidden`），形状检查全部通过。
一个 FFN 内部是 GELU-MLP 还是 SwiGLU，形状上看不出区别。

### 另外两处宽度比例错误

| 问题 | 上游约定 | 教学版原值 | 扩张 |
|---|---|---|---|
| Vision attention | `qkv = Linear(dim, dim*3)`（`num_heads*head_dim == dim`） | head_dim 独立取 128 | **16×** |
| 主模型 VLM | `head_dim = hidden/num_heads`（q 输出 == hidden） | head_dim 写死 128 | **8×** |

上游 VLM 的 q_proj 输出**等于** hidden（2048→2048，无扩张）；
Expert 才显式扩张（768→2048）。教学版让两边都扩张，破坏了这一结构。

### 修复

1. 新增显式 `SwiGLU` 模块，替换全部 5 处 FFN
2. `vision_head_dim = vision_hidden // vision_num_heads`（4×32=128）
3. `head_dim = vlm_hidden // num_heads`（256/16=16），VLM 侧恢复 1.0×
4. `patch_embed` 补 `bias=False`

### 修复后的收益（意外的好结果）

| 项 | 修复前 | 修复后 |
|---|---|---|
| 参数量 | 9.06 M | **4.00 M** |
| 推理耗时 | 118 ms | **40 ms** |
| 峰值内存 | 0.35 GB | **0.26 GB** |
| 训练 200 步 loss | 0.472 | **0.379** |

**参数量反而下降**——因为去掉了虚高的 8×/16× 扩张。更忠实反而更轻。

### 新增的检验（防止再漏）

`mechanism_check.py` 增加「FFN 结构检验」：

```
✓ vision block 的 MLP 是 SwiGLU
✓ SwiGLU 含 gate/up/down 三个投影（门控机制存在）
✓ vision SwiGLU 与上游公式一致（max|diff|=0.00e+00）
✓ VLM FFN 是 SwiGLU
✓ Expert FFN 是 SwiGLU
✓ gate_proj 置零后输出改变（门控真实参与计算）
```

最后一条最关键：**把 gate_proj 置零后输出必须变**，
证明门控不是摆设。

### 教训

> 「输入输出维度正确」≠「内部结构正确」。
> 必须逐类对照模块**内部**的参数结构：
> 有几个投影、什么激活、bias 有无。

---

## 8.11 第七阶段：按上游真实配置校正比例 + 补齐窗口注意力

### 全部内部宽度现在按**统一比例**缩放

| 项 | 上游 Qwen2.5-VL-3B | 教学版 | 比例 |
|---|---|---|---|
| vlm_hidden | 2048 | 256 | 0.125 |
| num_heads | 16 | 16 | **1.000** |
| head_dim | 128 | 16 | 0.125 |
| vlm_ffn | 11008 | 1376 | 0.125 |
| expert_hidden | 768 | 96 | 0.125 |
| expert_ffn | 2752 | 344 | 0.125 |
| vision_hidden | 1280 | 128 | 0.100 |
| vision_heads | 16 | 16 | **1.000** |
| vision_mlp_inter | 3420 | 342 | 0.100 |

**数据维度全部 1.000**：patch 14 / 256 patch / 64 token/相机 / prefix 264 / total 315 / flat 1176。

关键比例（与上游完全相同）：
- `vlm_ffn / vlm_hidden` = **5.375**
- `expert_ffn / expert_hidden` = **3.583**
- `expert q输出 / expert_hidden` = 256/96 = **2.667**

### 补齐窗口注意力（P22）

Qwen2.5-VL vision 不是纯全局注意力，而是 **window + full 混合**：
`window_size=112`、`fullatt_block_indexes=[7,15,23,31]`、depth=32。

教学版 2 层（0/1 都不在 fullatt 列表）→ **两层都是窗口注意力**：

```python
窗口边长 = 112 // 14 = 8 patch
16 patch/边 -> 2 x 2 = 4 个窗口，每窗口 8x8 = 64 token
```

⚠️ 掩码必须按**真实 patch 坐标**构造 —— 因为 patch 序列是 2×2 分组顺序，
按下标切窗口会切错。

验证：
```
✓ 可见对 16384 = 4 x 64²
✓ 每 token 可见 64 个
✓ 与坐标独立核对一致
✓ B13 窗口注意力 vs 全注意力输出不同（0.1110）
```

---

## 8.12 第十阶段修复：v1 的 max dims、图像归一化、tokenizer 确定性

### P0：max_state_dim / max_action_dim 由 32 改为 75

**九轮审计都漏了这一点。** 之前用的是 `arguments.py` 的 **argument 默认值 32**，
但 robotwin 实际使用的 `configs/vla/robotwin_load20000h.yaml:32-33` 覆盖为 **75**，
`Training_Config.md:37-38/111-112` 也写 75，全部 4 个 v1 配置都是 75。
`models/auto.py:94-96` 把 yaml 值赋给 config，用于构造
`state_proj` / `action_in_proj` / `action_out_proj`。

| 项 | 修复前 | 修复后（= 上游） |
|---|---|---|
| `max_state_dim` | 32 | **75** |
| `max_action_dim` | 32 | **75** |
| `state` / `actions` | (B,32) / (B,50,32) | (B,75) / (B,50,75) |

> 教训：核对配置要追到**实际生效的那一层**（命令行 > yaml > 代码默认值）。

### P1：补齐 image_processor 的 rescale / normalize

上游图像进 `image_processor` 会做 `do_rescale(÷255)` + `do_normalize`。
教学版之前直接把 `[0,1]` 原值送进 Conv3d。现已补齐：

```python
# Qwen2.5-VL-3B-Instruct/preprocessor_config.json
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD  = (0.26862954, 0.26130258, 0.27577711)
```

### P1：tokenizer 改为确定性哈希

原用 Python 内建 `hash()`，默认启用 `PYTHONHASHSEED` 随机化 ——
**同一文本在不同进程得到不同 token id**（训练与推理分进程会对不上）。
已改为 `zlib.crc32`，跨进程稳定。

### P2：把「视觉修正项」从死声明变成真实现

原注释声称图像会给 delta 加视觉修正项，但 `_make_images` 只是 state 的确定性函数，
视觉与 state 完全冗余。现在合成数据带一个**独立于 state** 的 `visual_cue`，
以 0.08 的小系数进入 delta，并把线索编码进图像斑块亮度 —— 视觉真正携带额外信息。

### P2：norm_stats 改用上游的直方图分位数

上游用 5000-bin 直方图 + `searchsorted`（`utils/normalize.py:139-150`），
教学版原用 `np.quantile` 精确分位数。已改为同一算法。

### P2：sincos 的逆变换与适用范围

补 `unnormalize` 的 `atan2(sin, cos)`；并加「sincos 只能用于
`observation.state.*`」的校验（与上游 `transform.py` 一致）。

---

## 9. 学习建议

按这个顺序做，每一步都有明确的"看到什么算懂了"：

| 步骤 | 命令 | 应该看到 |
|---|---|---|
| 1 | `python -m tinyvla.verify_dims` | 全部 ✓，尤其 `tokens_per_camera = 64` |
| 2 | `python -m tinyvla.overfit_check --steps 60` | 位置保留度 > 0.4 |
| 3 | `python -m tinyvla.train --steps 30` | loss 从 ~1.0 开始下降 |
| 4 | `python -m tinyvla.train --steps 800` | loss 降到 ~0.5 以下 |
| 5 | 读 `tinyvla/model.py` 的 `JointBlock` | 理解为什么两路 hidden 不同还能拼接 |

**最值得动手改的三个地方**（改完看 loss 怎么变，比读代码有效得多）：

1. `config.py` 里把 `expert_hidden` 改成 `vlm_hidden` 同样的值 → 验证"拼接靠的是
   num_heads×head_dim 而不是 hidden"，结果应该几乎不变。
2. `config.py` 里把 `vlm_causal` 打开（v2 的做法）→ 观察 prefix 掩码从双向变因果，
   跑 `verify_dims` 能直接看到掩码矩阵的变化。
3. `data.py` 里把 `chunk_size` 改成 10 → 序列变短，速度变快，loss 曲线形状类似。

---

## 10. 代码地图：教学版 ↔ 上游

| 教学版 | 上游 | 说明 |
|---|---|---|
| `tinyvla/config.py` | `configs/vla/robotwin_load20000h.yaml`<br>`utils/arguments.py` | 维度契约 |
| `tinyvla/data.py` | `data/vla_data/{base_dataset,transform,utils}.py` | 数据管线 |
| `tinyvla/model.py::VisionEncoder` | `qwenvl_in_vla.py` vision tower | patch→ViT→spatial merge |
| `tinyvla/model.py::JointBlock` | `modeling_pi0.py::PaliGemmaWithExpertModel` | 双流联合注意力 |
| `tinyvla/model.py::TinyVLA.forward` | `modeling_lingbot_vla.py::FlowMatching.forward` | flow matching |
| `tinyvla/model.py::sample_actions` | 同名方法 | Euler 积分去噪 |
| `tinyvla/model.py::make_att_2d_masks` | `pi0/utils.py` | 注意力掩码 |
| `tinyvla/train.py` | `tasks/vla/train_lingbotvla.py` | 训练循环 |
| `tinyvla/verify_dims.py` | —（教学版新增） | 维度自检 |
| `tinyvla/overfit_check.py` | —（教学版新增） | 实现正确性验证 |

## 11. 下一步：接真实数据

理解完之后，把合成数据换成真实数据只需要三步：

1. **数据集**：按上游 `experiment/robotwin/README.md` 准备 LeRobot v3.0 格式。
2. **替换数据源**：把 `SyntheticVLADataset._generate_episode` 换成真实读取。
   上游 `VLADataset.__getitem__` 用 `delta_timestamps` 一次性取 50 帧动作。
3. **归一化统计**：用上游 `scripts/compute_norm.py` 在真实数据上重算
   （教学版的 `compute_norm_stats` 结构与之相同，可直接对照）。

模型侧不用改——维度契约已经对齐。

## 12. 参考文献

- LingBot-VLA 论文与项目页：见 `vla/lingbot-vla/README.md`
- π0（flow matching + action expert 的原始设计）：Physical Intelligence
- 上游源码：`../vla/lingbot-vla/`（本仓库内，已 subtree 合入）
