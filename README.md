# learn_model

机器人学习 / 视觉-语言-动作（VLA）方向的模型代码与研究记录合集。

## 目录结构

```
learn_model/
├── README.md                 本文件
├── .gitignore
├── vla/
│   ├── lingbot-vla/          LingBot-VLA v1
│   └── lingbot-vla-v2/       LingBot-VLA v2
└── wam/                      预留目录
```

## 子项目

| 路径 | 上游仓库 | 说明 |
| --- | --- | --- |
| `vla/lingbot-vla` | https://github.com/Robbyant/lingbot-vla | LingBot-VLA v1，务实的视觉-语言-动作基础模型 |
| `vla/lingbot-vla-v2` | https://github.com/Robbyant/lingbot-vla-v2 | LingBot-VLA v2 |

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
