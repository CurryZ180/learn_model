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
├── learn_lingbot_vla/        ★ 从零读懂 LingBot-VLA 训练流程（CPU 可跑通）
└── wam/                      预留目录
```

## 子项目

| 路径 | 上游仓库 | 说明 |
| --- | --- | --- |
| `vla/lingbot-vla` | https://github.com/Robbyant/lingbot-vla | LingBot-VLA v1，务实的视觉-语言-动作基础模型 |
| `vla/lingbot-vla-v2` | https://github.com/Robbyant/lingbot-vla-v2 | LingBot-VLA v2 |
| [`learn_lingbot_vla`](learn_lingbot_vla/README.md) | 本项目原创 | 无 GPU 也能跑通的原理教学版 |

### learn_lingbot_vla 是什么

上面两个 `vla/` 下的仓库是**上游原版**，需要 8×A100 和几十 GB 数据才能跑。
[`learn_lingbot_vla`](learn_lingbot_vla/README.md) 是一个**同构缩小版**：

- **数据维度与上游完全一致**：224×224 图像、patch 14、spatial merge 2 →
  每相机 64 token、3 相机共 192 token、语言 72、prefix 264、chunk 50、
  suffix 51、序列总长 315、max_state_dim/max_action_dim 32、去噪 10 步
- **原理完全一致**：flow matching（`x_t = t·noise + (1-t)·a`，`u_t = noise - a`）、
  VLM + action expert 双流联合注意力、π0 式注意力掩码
- **模型可缩放**：8.75M 参数，CPU 上约 1.2 秒/步，几分钟就能看到 loss 下降
- 附带 `verify_dims.py`（维度自检）和 `overfit_check.py`（实现正确性三级判据）

```bash
cd learn_lingbot_vla
python -m tinyvla.verify_dims      # 先跑这个，确认维度契约
./run_all.sh --quick               # 一键跑通（约 3 分钟）
```

详见 [learn_lingbot_vla/README.md](learn_lingbot_vla/README.md)，
其中「踩坑记录」一节记录了复刻过程中真实遇到的 5 个问题。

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
