# 从零读懂 LingBot-VLA 训练流程（CPU 可跑通版）

> 面向「读完论文和代码，但没跑过」的人。目标不是复现 4B 模型，而是
> **在一台没有 GPU 的笔记本上，把整条训练链路的每一环都跑通、每一个维度都讲清**。

---

## 0. 先回答三个最常被问的问题

**Q1：我没有 8 张 A100，能学吗？**
能。训练流程的正确性与模型大小无关。本教学版用 8.75M 参数的「同构缩小版」，
在 CPU 上 ~1.2 秒/步，几分钟就能看到 loss 下降。**维度与上游完全一致**（见第 3 节）。

**Q2：为什么要缩小模型，不能直接用 4B？**
4B 模型光是加载就需要 ~8GB（bf16），前向一次要几十 GB 显存。CPU 上单步要几分钟，
且无法验证你对流程的理解——你只会看到它卡住。缩小到 8.75M 后，**结构一一对应**，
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
| 每相机 patch 数 | 16² = 256 | 224/14 = 16 |
| **每相机 token 数** | **64** | 256 / (2²) = 64 |
| 相机数 | 3 | top / wrist_left / wrist_right |
| **视觉 token 总数** | **192** | 3 × 64 |
| 语言 token | 72 | `tokenizer_max_length` |
| **prefix 长度** | **264** | 192 + 72 |
| chunk_size | 50 | 一次预测 50 步动作 |
| **suffix 长度** | **51** | 1 (state) + 50 (action) |
| **序列总长** | **315** | 264 + 51 |
| max_state_dim | 32 | 不足补零 |
| max_action_dim | 32 | 不足补零 |
| 真实动作维度 | 14 | 双臂 6×2 + 夹爪 1×2 |
| 去噪步数 | 10 | `num_steps` |

> **`64` 这个数字值得记**：224/14=16，得到 16×16 个 patch = 256，
> 再经 Qwen 的 2×2 spatial merge → 256/4 = **64 个 token**。
> 上游代码注释里反复出现的 `768+48`、`llm_image_token_size**2` 都源于此。

### 3.2 各张量的形状

| 张量 | 形状 | 含义 |
|---|---|---|
| `images` | (B, 3, 3, 224, 224) | B × 3相机 × RGB × H × W |
| `img_masks` | (B, 3) | 相机是否有效（缺相机时 False） |
| `state` | (B, 32) | 14 真实 + 18 padding |
| `actions` | (B, 50, 32) | chunk × (14 真实 + 18 padding) |
| `lang_tokens` | (B, 72) | 指令 token |
| `lang_masks` | (B, 72) | padding 为 False |
| `joint_mask` | (B, 32) | 前 14 为 True |
| `x_t` / `u_t` / `v_t` | (B, 50, 32) | 带噪动作 / 目标速度 / 预测速度 |
| `loss` | (B, 50, 32) → mean | 逐元素 L1 |

### 3.3 双流结构（这两个宽度**故意不同**）

| 流 | 输入 | hidden | 层数 |
|---|---|---|---|
| VLM | 图像 192 + 语言 72 = 264 | 上游 2048 / 教学 256 | 上游 36 / 教学 2 |
| Expert | state 1 + action 50 = 51 | 上游 768 / 教学 192 | 上游 36 / 教学 2 |

**关键理解**：两路 hidden 不同（2048 vs 768），为什么能拼在一起做联合注意力？

因为拼接的不是 hidden，而是 **`num_heads × head_dim`**，两边都是 `16 × 128 = 2048`。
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
  ├─ 5) prepare_state/action 补到 max_state_dim=32 / max_action_dim=32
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

### 坑 3（**最关键**）：逐位置信息在 `action_time_mlp` 里被抹平

这是最隐蔽的一个。`embed_suffix` 把 `[action_emb, time_emb]` 拼接后过 MLP：

```python
time_emb = time_emb.expand(-1, 50, -1)                # 对 50 个位置完全相同！
action_time_emb = torch.cat([action_emb, time_emb], -1)
action_time_emb = self.action_time_mlp_out(silu(self.action_time_mlp_in(action_time_emb)))
```

`time_emb` 对所有位置一样，是"常数项"；`action_emb` 才携带 `x_t` 的逐位置信息。
两层 MLP 之后，输出被常数项主导，**逐位置方差从 0.49 塌到 0.034**（掉了 93%）。

后果：模型分不清 50 个动作位置，只能输出近似常数，loss 死死卡在
「预测常数」的理论下限 **0.93** 左右，怎么加宽加深都无效（实测 L=2→4→6、W=192→384→512 全无效）。

**定位方法**（这个思路值得记住）：让所有位置的 noise 相同，此时无需区分位置——
如果 loss 立刻能降到 0.07，就证明实现是对的、问题纯粹出在位置区分上。

```python
# 决定性实验
noise = torch.randn(b,1,32).expand(-1,50,-1)   # 各位置相同
# → loss 0.0746，而正常情况卡在 0.80
```

**修法**：给融合结果加一条来自 `action_emb` 的残差，显式保住逐位置信号：

```python
action_time_emb = self.action_time_mlp_out(silu(self.action_time_mlp_in(cat)))
action_time_emb = action_time_emb + action_emb     # ← 加这条
```

修复后逐位置 std 从 0.034 恢复到 0.289（8 倍），`overfit_check` 里报告的
「suffix 输出 / x_t 输入 跨位置 std 比」从 0.07 升到 **0.584**（阈值 0.40），
L1 损失从卡死 0.80 降到 **0.195**，且随步数继续下降。

> 上游为什么没这个问题？因为 `proj_width=768`、36 层，「容量冗余」掩盖了它。
> 缩小模型时这类问题才会暴露——**这正是做教学版的价值**。

### 坑 4：别拿随机 noise 做"能否过拟合"的判据

一开始我用「同一 batch 反复训练」验证实现，loss 卡在 0.8 就以为有 bug。
其实这是**误判**：`u_t = noise - actions` 中 noise 每次重新采样，
模型学的是**条件分布的期望速度场**，不是精确的 `u_t`，所以不可能到 0。

说明：这个 0.033 是在**修好「坑 3」之前**测的。当时之所以能降到 0.033，
是因为固定 noise 后模型只需输出一个常数、不需要区分 50 个位置——恰好绕过了
位置塌缩那个 bug。**这也正说明单靠一个 loss 数字会骗人**：必须同时看
「位置信息保留度」和「三个级别」才判得准。修好坑 3 之后，同样的固定条件能到
**0.195 且随步数继续下降**，而三级判据全部正常。

修复「坑 3」后的实测（`python -m tinyvla.overfit_check`，150 步，可复现）：

| 条件 | 损失 | 说明 |
|---|---|---|
| L1 固定 noise + 固定 t | **0.050** | 目标确定 → 必须能降到这里 |
| L2 随机 noise，固定 t | 0.308 | 需从 x_t 反解 |
| L3 随机 noise + 随机 t | 0.379 | 真实训练条件 |

**判据用「L3 / L1 的比值」而不是绝对值**，因为绝对值会随 batch 大小、数据集
难度漂移，但「L1 结构性地比 L3 收敛得好得多」这个关系是稳定的。
实测比值 **7.5x**，判为通过。修复坑 3 之前这个比值接近 1（两者都卡在 0.8）。

> 这也是一个方法论教训：**单个 loss 数字会骗人**。必须同时看
> ①位置信息保留度 ②三级判据的比值 ③与朴素基线的对比，才能判断实现对不对。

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

实测 800 步后：训练 loss 1.03 → **0.438**，单步 L1 明显下降，`overfit_check`
三级判据全过（L3/L1 = 7.5x），**实现层面是正确的**。

但用 `sample_actions()`（10 步 Euler 去噪）生成动作后，与「恒输出 state」
这个朴素基线相比反而更差：

| 方法 | 动作 MAE（归一化空间） |
|---|---|
| 训练出的模型 `sample_actions` | 0.508 |
| 朴素基线：恒输出 state | **0.113** |
| 恒输出 0 | 0.520 |
| 随机噪声 | 0.932 |

把去噪步数加到 50、200 也没有改善（0.571 / 0.567）。原因有两层：

1. **教学版的数据太「确定」**：每个 state 只对应一条轨迹，但训练时 noise 是
   逐元素独立随机的。flow matching 学的是**条件期望速度场** `E[noise-a | x_t,t]`，
   当噪声完全不可预测时，这个期望会把轨迹细节平均掉。
   真实 VLA 数据里动作本身带有多模态、且 state 信息更丰富，情况不同。
2. **模型容量**：8.75M 参数、2 层，要同时学会「从 state 推断 a」+「从 x_t 反解 noise」
   两件事，800 步并不够。

**所以这个教学版的定位是：让你把「数据 → 模型 → 损失 → 反传 → 采样」整条链路
跑通、把每个维度和每处数学看清**，而不是产出一个能用的策略。若要做能用的策略，
需要真实数据 + 大模型 + GPU，见第 10 节。

这个局限本身也有价值：它让你亲眼看到 **flow matching 里「训练目标」和
「最终采样质量」是两件不同的事**——这是读论文时最容易忽略的一点。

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
2. `model.py` 里把 `embed_suffix` 末尾的 `+ action_emb` 删掉 → 亲手复现「坑 3」，
   loss 会卡在 0.8 上不去。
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
