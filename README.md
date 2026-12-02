# learn_model

机器人学习 / 视觉-语言-动作（VLA）方向的模型代码与研究记录合集。

## 目录结构

```
learn_model/
├── README.md                 本文件
├── .gitignore
├── vla/
│   ├── lingbot-vla/          LingBot-VLA v1（上游原版）
│   └── lingbot-vla-v2/       LingBot-VLA v2（上游原版）
├── learn_lingbot_vla/        ★ 从零读懂 LingBot-VLA v1 训练流程（CPU 可跑通）
├── learn_lingbot_vla_v2/     ★ 从零读懂 LingBot-VLA v2 训练流程（CPU 可跑通）
└── wam/                      预留目录
```

## 子项目

| 路径 | 上游仓库 | 说明 |
| --- | --- | --- |
| `vla/lingbot-vla` | https://github.com/Robbyant/lingbot-vla | LingBot-VLA v1，务实的视觉-语言-动作基础模型 |
| `vla/lingbot-vla-v2` | https://github.com/Robbyant/lingbot-vla-v2 | LingBot-VLA v2 |
| [`learn_lingbot_vla`](learn_lingbot_vla/README.md) | 本项目原创 | **v1** 原理教学版，维度与上游一致 |
| [`learn_lingbot_vla_v2`](learn_lingbot_vla_v2/README.md) | 本项目原创 | **v2** 原理教学版，含 MoE / AdaRMSNorm |

### learn_lingbot_vla 是什么

上面两个 `vla/` 下的仓库是**上游原版**，需要 8×A100 和几十 GB 数据才能跑。
[`learn_lingbot_vla`](learn_lingbot_vla/README.md) 是一个**同构缩小版**：

- **数据维度与上游完全一致**：输入是 patch 序列 `(3, 256, 1176)`
  （`1176 = 3×2×14×14`，不是原始图像）→ 每相机 64 token、3 相机共 192、
  语言 72 → prefix 264；chunk 50 → suffix 51；总长 315；
  `max_state_dim/max_action_dim=32`；state/action 拼接后 16 维、
  其中 `joint_mask` 只点亮真实 14 维（中间带空洞）；去噪 10 步
- **原理完全一致**：flow matching（`x_t = t·noise + (1-t)·a`，`u_t = noise - a`）、
  VLM + action expert 双流联合注意力、π0 式注意力掩码
- **模型可缩放**：v1 4.75M 参数 / 33ms 推理；v2 19.6M 参数 / 75ms（含 KV cache）
- 附带 `verify_dims.py`（维度自检）和 `overfit_check.py`（实现正确性三级判据）

```bash
cd learn_lingbot_vla
python -m tinyvla.verify_dims      # 先跑这个，确认维度契约
./run_all.sh --quick               # 一键跑通（约 3 分钟）
```

### learn_lingbot_vla_v2 是什么

对应 `vla/lingbot-vla-v2` 的**同构缩小版**。flow matching 数学与 v1 完全相同，
重点是 v2 真正改动的部分：

| 项 | v1 | v2 |
|---|---|---|
| VLM | Qwen2.5-VL-3B 风格 | Qwen3-VL-4B 风格 |
| expert attention | 16 头（共用） | **32 头（独立配置）** |
| expert FFN | MLP | **MoE 32专家/top-4** |
| 时间注入 | 拼进 action token | **AdaRMSNorm** |
| 归一化 | `bounds_99`（clamp ±1.5） | **`bounds_99_woclip`（不裁剪）** |
| max_state/action_dim | 32 | **55** |
| prefix 注意力 | 双向 | **因果（vlm_causal）** |
| 优化器 | AdamW | **Muon** |

数据维度与 v2 一致：patch 序列 `(3, 256, 1176)`、每相机 64 token、
prefix 264 / suffix 51 / 总长 315、`max_*_dim=55`、
`joint_mask` 只点亮真实 14 维（中间带空洞）。

**实测**（600 步，CPU 约 20 分钟）：loss 1.05 → **0.231**，采样 MAE **0.177**
（v1 同条件 0.281），MoE 8 个专家全部活跃、负载均衡。

### 两个版本的关系

```
learn_lingbot_vla  (v1) ── 先读：flow matching 数学 + 双流结构 + 注意力掩码
        ↓
learn_lingbot_vla_v2 (v2) ── 再读：MoE + AdaRMSNorm + woclip + 55 维 + 因果 prefix
```

各附自检工具：

| 工具 | 作用 |
|---|---|
| `python -m tinyvla.verify_dims` | v1 维度契约校验（逐项对照上游源码） |
| `python -m tinyvla.regression` | v1 全量回归（10 项） |
| `python -m tinyvla.mechanism_check` | **v1 机制级检验**（桩替换 + 因果敏感性） |
| `python -m tinyvla.overfit_check` | v1 实现正确性三级判据 |
| `python -m tinyvla2.verify_dims --show-diff` | v2 维度校验 **+ v1↔v2 差异表** |
| `python -m tinyvla2.regression` | v2 全量回归（10 项） |
| `python -m tinyvla2.mechanism_check` | **v2 机制级检验** |
| `python -m tinyvla2.moe_check` | v2 MoE 专项检查（路由/均衡/fp32/梯度） |

### 审计记录

这套教学版经过了四轮独立复审，过程记录在：

| 文档 | 内容 | 结论 |
|---|---|---|
| [AUDIT_蚂蚁灵波VLA教学版.md](AUDIT_蚂蚁灵波VLA教学版.md) | 首次审计，发现 P1/P2/P3 | ③ 架构相似但核心有差异 |
| [FIXES_修改追踪记录.md](FIXES_修改追踪记录.md) | P4/P5 修复追踪 | — |
| [AUDIT3_独立复审报告.md](AUDIT3_独立复审报告.md) | 独立复审，发现 **P2 是死代码** | ❌ 不通过 |
| [AUDIT4_修复后独立复审报告.md](AUDIT4_修复后独立复审报告.md) | 修复后复审（独立重算验证） | ✅ 有条件通过 |
| [AUDIT5_第五阶段独立审计与修复报告.md](AUDIT5_第五阶段独立审计与修复报告.md) | 再审计：发现 FFN 全部不是 SwiGLU | ✅ 有条件通过（96 分） |
| [AUDIT6_第六阶段独立核查与修复报告.md](AUDIT6_第六阶段独立核查与修复报告.md) | 再核查：发现 v2 缺失 M-RoPE | ✅ 有条件通过（97 分） |
| [AUDIT7_第七阶段全面核查与修复报告.md](AUDIT7_第七阶段全面核查与修复报告.md) | 拿到上游真实 config：修正 v2 数据维度、vision 结构、M-RoPE interleaved | ✅ 有条件通过（99 分自评） |
| [AUDIT8_第八阶段独立核查报告.md](AUDIT8_第八阶段独立核查报告.md) | **3 个独立审计员复核：99 分不成立，确认 4 项实质缺陷** | ❌ 不通过（83 分） |
| [FIXES8_第八阶段修复记录.md](FIXES8_第八阶段修复记录.md) | 修复 4 项 P0 + 3 项 P1 + 自检补强 | ✅ 有条件通过（94 分） |
| [AUDIT9_第九阶段全面核查报告.md](AUDIT9_第九阶段全面核查报告.md) | 复算上轮 4 项 P0 全过；发现并修复 2 项新问题 | ✅ 有条件通过（95 分） |
| [AUDIT10_第十阶段全面深挖核查报告.md](AUDIT10_第十阶段全面深挖核查报告.md) | 4 个独立审计员深挖：**95 分不成立，确认 3 P0 + 3 P1 + 10 P2** | ❌ 不通过（72 分） |
| [FIXES10_第十阶段修复记录.md](FIXES10_第十阶段修复记录.md) | 修复 v1 max dims(32→75)、v2 effector/30维布局、图像归一化、tokenizer 确定性等 | ✅ **有条件通过（96 分）** |

两份最值得读的记录：

- **第三阶段**：**代码、注释、类名、文档全都齐全，`verify_dims` 与 `regression`
  全部通过，但 `grep -c 'self.rotary_emb(' = 0`** —— RoPE 从未运行过一次。
  这催生了 `mechanism_check.py`（机制级检验）。
- **第五阶段**：**全部 FFN 被写成 GELU-MLP，而原版是 SwiGLU**。
  输入输出维度完全一样，所以形状检查全部通过，前四轮都没发现。
  这催生了「模块内部参数结构逐类对照」的检查项。

**第六阶段**又推进了一层：改为**直接 import 上游源码模块**做逐函数数值对比
（`apply_rope` / `make_att_2d_masks` / `sample_beta` / `RMSNorm` / vision rope 全部 `0.00e+00`），
并由此发现 v2 实际用的是 **M-RoPE（3 通道多模态位置编码）**，而非普通 1D RoPE。

**第七阶段**则拿到了上游真实配置与源码文件（Qwen3-VL-4B `config.json` +
transformers v4.57.3 `modeling_qwen3_vl.py`），据此**推翻了自己前几轮的多处假设**：
v2 的 patch_size 其实是 16（不是 14）、vision MLP 是普通 GELU-tanh（不是 SwiGLU）、
主模型是 32 头且有 1.6× 扩张、M-RoPE 是 interleaved 且 theta=5e6。

四个教训合起来就是：
> 「代码存在」≠「被执行」；「维度正确」≠「结构正确」；
> 「结构对了」≠「公式细节一致」；**「同代规律类推」≠「跨代也成立」**。

每轮都靠**新的验证手段**发现前一轮手段的盲区：
桩替换查出死代码 → 结构对照查出 FFN → 源码级数值对比查出 M-RoPE。

详见 [learn_lingbot_vla/README.md](learn_lingbot_vla/README.md) 与
[learn_lingbot_vla_v2/README.md](learn_lingbot_vla_v2/README.md)。
其中 v1 的「踩坑记录」一节记录了复刻过程中真实遇到的 5 个问题，
包括一次**我自己的误判**（把随机初始化的正常现象当成 bug），值得一读。

两个子项目都以 **git subtree** 方式合入本仓库（`--prefix=vla/lingbot-vla`、
`--prefix=vla/lingbot-vla-v2`），因此**保留了各自上游的完整提交历史**：可以直接用
`git log vla/lingbot-vla` 查看上游的每一次提交，也可以用下面的命令从上游同步更新。

### 从上游同步更新

```bash
# 直接把上游 main 合入对应子目录（产生一个 merge 提交）
git subtree pull --prefix=vla/lingbot-vla \
    https://github.com/Robbyant/lingbot-vla.git main -m "sync lingbot-vla upstream"

git subtree pull --prefix=vla/lingbot-vla-v2 \
    https://github.com/Robbyant/lingbot-vla-v2.git main -m "sync lingbot-vla-v2 upstream"
```

### 把本地改动回推到自己的 fork（可选）

```bash
git subtree push --prefix=vla/lingbot-vla <fork-url> <branch>
```

## 子模块

`vla/lingbot-vla` 保留了两个上游 submodule，检出后需要初始化：

```bash
git submodule update --init --recursive
```

- `lingbotvla/models/vla/vision_models/lingbot-depth` → https://github.com/Robbyant/lingbot-depth
- `lingbotvla/models/vla/vision_models/MoGe` → https://github.com/microsoft/MoGe.git

## 使用

各子项目自身的安装、训练、评测说明见其目录内的 README：

- [vla/lingbot-vla/README.md](vla/lingbot-vla/README.md)
- [vla/lingbot-vla-v2/README.md](vla/lingbot-vla-v2/README.md)

## 许可证

各子项目遵循其目录内的 `LICENSE`（均为 Apache-2.0）。
