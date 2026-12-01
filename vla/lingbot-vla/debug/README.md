# LingBot-VLA CPU 调试脚本

这套脚本的目标：**在笔记本 CPU 上理清训练链路和数据流**，不加载 3B 模型、不依赖 GPU、
不下载权重、不需要 LeRobot 数据集。

已经在当前机器上创建了独立环境：

```bash
conda create -n lingbot-debug python=3.12 -y
conda activate lingbot-debug
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.51.3 einops numpy==1.26.4 pyyaml ipdb pydantic pillow
```

> 不要复用现有的 `lerobot` / `recon` / `maddpg` 环境：
> 前者是 ROS 环境且没有 torch，后者的 torch 1.x 和 `transformers 4.51.3` 不兼容。

这个环境装的是 **CPU 版 torch**，所以即使修好 NVIDIA 驱动，`00_env.py` 里
`cuda available` 仍然是 False。这是故意的：这套脚本不需要 GPU，也不会误用显存。
以后要做 tiny GPU smoke，再单独装 CUDA 版 torch。

## 运行

```bash
conda activate lingbot-debug
cd /home/zjh/work_space/vla/lingbot-vla

# 一次跑完
PY=/home/zjh/miniforge3/envs/lingbot-debug/bin/python bash debug/run_all.sh

# 或单独跑
python debug/00_env.py
python debug/01_data_probe.py
python debug/02_teacher_probe.py
python debug/03_flow_sandbox.py
python debug/04_config_check.py
python debug/05_real_shape_sandbox.py --steps 3
```

## 每个脚本验证什么

| 脚本 | 验证内容 | 依赖 |
|---|---|---|
| `00_env.py` | Python/torch/transformers 版本、CUDA 状态、真实模型文件能否 import | 无 |
| `04_config_check.py` | 检查训练 YAML 和代码硬编码假设是否一致（3 视角、64 image tokens、256 depth tokens…） | CPU |
| `01_data_probe.py` | `FeatureTransform.apply`：images / pil_images / state / actions / masks 的 shape 和 dtype | CPU |
| `02_teacher_probe.py` | teacher 接口：`pil_images -> (B*3, 256, 1024)` bf16、detach | CPU |
| `03_flow_sandbox.py` | **核心**：真实 `FlowMatching` 方法 + FakeVLM，toy 维度，验证 query 注入、attention mask、Proj、loss、梯度 | CPU |
| `05_real_shape_sandbox.py` | 同一条链路，但维度**完全来自你的 YAML**（2048/64/8/256/1024/75/50），并跑 forward → backward → optimizer.step | CPU |

## 核心思路

`03_flow_sandbox.py` 不初始化 3B 模型：

```python
m = FlowMatching.__new__(FlowMatching)   # 跳过 __init__
nn.Module.__init__(m)
m.qwenvl_with_expert = FakeVLM(...)      # 只替换 VLM
# 其余方法绑定真实实现：
m.embed_prefix = types.MethodType(FlowMatching.embed_prefix, m)
m.depth_emb_forward = types.MethodType(FlowMatching.depth_emb_forward, m)
m._emb_loss = types.MethodType(FlowMatching._emb_loss, m)
```

因此跑的是**仓库里的真实代码路径**，只是张量很小。适合快速定位：

- `embed_prefix` 里 query 是不是拼在正确位置；
- `make_att_2d_masks_with_query` 有没有把三视角隔离；
- `depth_emb_forward` 的 `chunk_size*3` / `num_task_tokens*3` 切片对不对；
- `TaskTokenDepthHead` 输出维度是否等于 teacher token 维度；
- loss 是否能反传到 `depth_align_embs` 和 Proj；
- teacher target 是否真的 detach。

## toy 维度 vs 真实维度

这两个脚本回答的是不同问题：

| 脚本 | 维度 | 回答的问题 |
|---|---|---|
| `03_flow_sandbox.py` | hidden=32、4 image tokens、4 depth tokens | **逻辑对不对**（拼接顺序、mask、切片） |
| `05_real_shape_sandbox.py` | 从 YAML 读取：2048 / 64 / 8 / 256 / 1024 / 75 / 50 | **真实维度和源码是否一致** |

`05` 会打印：

```text
prefix length      : 288      # 3*64 + 3*8 + 72
depth_preds         : (3, 256, 1024)
depth target        : (3, 256, 1024)
vla losses          : (1, 50, 75)
```

并跑：

```text
forward -> total_loss = vla_loss + 0.004 * depth_loss_raw
        -> backward -> clip_grad_norm -> optimizer.step
```

所以“没加载权重”只影响**数值**，不影响**维度、切片、mask 和梯度路径**。
`05` 里唯一的替身是 VLM 内部（用小的线性层代替 Qwen），
`FlowMatching`、`Proj`、loss、optimizer step 都是仓库源码。

## 训练过程逐步对应

| 步骤 | 真实代码 | 调试脚本 |
|---|---|---|
| 1. 读一条数据 | `VLADataset.getdata` → `FeatureTransform.apply` | `01_data_probe.py` |
| 2. 生成 teacher target | `get_depth_target`：MoGe → LingBot-Depth | `02_teacher_probe.py` |
| 3. 图像/语言编码 | `embed_image` / `embed_language_tokens` | `05` 的 FakeVLM |
| 4. 注入 3×8 个 query | `embed_prefix` 1584-1589 | `03` / `05` |
| 5. 三视角隔离 mask | `make_att_2d_masks_with_query` | `03` 打印 mask 行 |
| 6. VLM 前向 | `qwenvl_with_expert.forward` | `05` 的 FakeVLM.forward |
| 7. 切出 image/query token | `depth_emb_forward` 1861-1865 | `05` 打印 shape |
| 8. Proj 投影到深度空间 | `TaskTokenDepthHead` / `TaskTokenResampler` | `05` 的真实 Proj |
| 9. 蒸馏 loss | `_emb_loss` → `smooth_l1_loss` | `05` 的 `depth_raw` |
| 10. 动作流匹配 loss | `F.mse_loss(u_t, v_t)` | `05` 的 `vla loss` |
| 11. 总 loss + 反传 + 更新 | `total_loss = vla + 0.004*depth`，`backward`，`optimizer.step` | `05` 的 3 步循环 |

真实训练只是把第 3、6 步换成 Qwen 真实权重，把第 2 步换成真实 MoGe/LingBot-Depth，
其余的数据流、mask、切片、loss 结构完全一样。

## 期望的关键 shape

v1 默认配置：3 视角、224 输入、8x8=64 image tokens/视角、8 个 task tokens、
256 个 depth tokens、depth dim 1024。

```
images            (B, 3, 256, 1176)
pil_images        (B, 3, 3, H, W) uint8
img_masks         (B, 3)
state             (B, 75)
actions           (B, 50, 75)

img_emb           (B, 192, 2048)       # 3 * 64
align_embs        (B, 24, 2048)        # 3 * 8
prefix            (B, 192+24+L, 2048)

image_embs        (B*3, 64, 2048)
align_embs        (B*3, 8, 2048)
context           (B*3, 72, 2048)
depth_preds       (B*3, 256, 1024)
depth_targets     (B*3, 256, 1024)
loss              scalar
```

## 重要契约

`depth_emb_forward` 和 `make_att_2d_masks_with_query` 都硬编码了：

```python
chunk_size = llm_image_token_size ** 2   # 8*8 = 64
num_views  = 3
```

如果换图片尺寸、processor 或视角数，这两处会静默切错。`01_data_probe.py` 和
`03_flow_sandbox.py` 都会显式断言这些契约。

## 断点调试

`03` 和 `05` 都支持 `--break-at`，断点会停在**当前函数的栈帧**，
所以局部变量（`att`、`prefix_embs`、`loss_vla`…）可以直接 `p`。

```bash
# 03：逻辑/mask 调试
python debug/03_flow_sandbox.py --break-at mask
python debug/03_flow_sandbox.py --break-at prefix mask depth loss

# 05：真实维度 + 训练 step 调试
python debug/05_real_shape_sandbox.py --steps 0 --break-at loss
python debug/05_real_shape_sandbox.py --steps 3 --break-at backward step

# 想用 ipdb 的彩色界面
PYTHONBREAKPOINT=ipdb.set_trace python debug/03_flow_sandbox.py --break-at mask
```

断点名称：

- `01_data_probe.py`：`item`、`batch`、`all`
- `02_teacher_probe.py`：`target`、`all`
- `03_flow_sandbox.py`：`build`、`prefix`、`mask`、`forward`、`depth`、`loss`、`backward`、`all`
- `05_real_shape_sandbox.py`：`batch`、`forward`、`loss`、`backward`、`step`、`all`

进入 pdb 后常用命令：

```text
p att.shape                 # 打印
pp att[0, 12]               # pretty print
l                           # 当前代码上下文
w                           # 调用栈
up / down                   # 切换栈帧
n                           # 下一行
s                           # 进入函数
c                           # 继续
q                           # 退出
```

例如在 `--break-at mask` 停下来后：

```text
(Pdb) p att.shape
torch.Size([2, 23, 23])
(Pdb) p prefix_embs.shape
torch.Size([2, 23, 32])
(Pdb) p q_start, q_end
(12, 18)
(Pdb) pp att[0, 12]
```

也可以从第一行开始单步：

```bash
python -m pdb debug/03_flow_sandbox.py
```

### 直接断在源码行（不用改源码）

`03` / `05` 调用的是真实的 `depth_emb_forward`，所以可以直接在
`modeling_lingbot_vla.py:1870` 下断点：

```bash
python -m pdb debug/05_real_shape_sandbox.py --steps 0

(Pdb) b /home/zjh/work_space/vla/lingbot-vla/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py:1870
(Pdb) c
(Pdb) p align_embs.shape
torch.Size([3, 72, 2048])      # 每个视角 64 image + 8 query
(Pdb) p depth_preds.shape
torch.Size([3, 256, 2048])     # 投影前的 query
(Pdb) n
(Pdb) p depth_preds.shape
torch.Size([3, 256, 1024])     # Proj 输出，和 teacher target 对齐
```

这一步非常直观：`1870` 行执行前后，`depth_preds` 从 `(B*3, 256, 2048)`
变成 `(B*3, 256, 1024)`，就是 `Proj` 的维度对齐。

## 真实训练时的断点位置

| 位置 | 看什么 |
|---|---|
| `tasks/vla/train_lingbotvla.py:358` | `pil_images`、`depth_targets` 的 shape/dtype |
| `tasks/vla/train_lingbotvla.py:362` | `micro_batch` 的所有 key |
| `modeling_lingbot_vla.py:1588` | prefix 拼接后的长度 |
| `modeling_lingbot_vla.py:1708` | `att_2d_masks` 是否被 query mask 改写 |
| `modeling_lingbot_vla.py:1724` | `outputs_embeds`、`suffix_out` 的 shape |
| `modeling_lingbot_vla.py:1862` | query token 的切片范围 |
| `modeling_lingbot_vla.py:1870` | `depth_preds` 的 shape |
| `modeling_lingbot_vla.py:1872` | `depth_preds[img_masks]`、`depth_targets[img_masks]` |
| `modeling_lingbot_vla.py:1897` | loss 数值、是否 NaN |

真实训练断点注意事项：

- 先把 `data.num_workers` 设为 `0`，否则 pdb 会断在 DataLoader 子进程里；
- 用单进程：`torchrun --nproc-per-node 1 ...`，或者设置 `RANK=0 LOCAL_RANK=0 WORLD_SIZE=1` 后直接 `python tasks/vla/train_lingbotvla.py ...`；
- 多卡训练时只让 rank 0 停：`if args.train.global_rank == 0: breakpoint()`，其他 rank 用 `dist.barrier()`，否则会互相等待超时；
- 开 `PYTHONBREAKPOINT=ipdb.set_trace` 后，在目标行前加 `breakpoint()` 即可。

## 下一步

- 想把真实数据接进来：单独安装 `lerobot==0.4.2`，再用 `VLADataset` 替换
  `01_data_probe.py` 里的手写 item。
- 想跑真实模型：到 24GB+ 显存的机器上，用 `configs/vla/debug_depth.yaml`
  单进程 `torchrun --nproc-per-node 1`，先 `data_parallel_mode=ddp`、
  `use_compile=false`、`num_workers=0`。
- 这台笔记本是 RTX 4060 Laptop 8GB，不适合训练 3B + depth teacher；tiny GPU
  smoke 可以，但真实训练建议服务器或云 GPU。

## 说明

这些脚本不修改仓库代码，只通过 `_bootstrap.py` 注入 lerobot stub 并绕过
`lingbotvla.models.__init__` 的重型 import。`lingbotvla/` 下的源码没有任何改动。
