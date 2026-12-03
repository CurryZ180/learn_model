# 第十一阶段修复记录

- 前置：`AUDIT11_第十一阶段源码一致性核查报告.md`
- 本轮：2 项 P0 + 2 项 P1 + 文档维度修正，并回归验证
- 日期：2026-12-03

---

## 0. 结论

| 项 | 状态 |
|---|---|
| P0-1 v2 `visual_cue` 未接入图像 | ✅ |
| P0-2 v2 最终 expert norm 误用 AdaRMSNorm | ✅ |
| P1-1 “v1 bounds_99 clamp” 错误表述 | ✅ |
| P1-2 v2 视觉维度沿用 v1 数值 | ✅ |
| P2 维度/注释过期 | ✅（可安全修正的全部处理） |
| 7 项自检 | ✅ 全部通过 |

---

## 1. P0-1：v2 视觉线索接入图像

**文件**：`learn_lingbot_vla_v2/tinyvla2/data.py`

```python
# 修复前
self._image_cache[idx] = prepare_images(self._make_images(ep.state), cfg)

# 修复后
self._image_cache[idx] = prepare_images(
    self._make_images(ep.state, ep.visual_cue), cfg)
```

**验证**：
```
used == with-cue: True
```
修复前 `used == no-cue: True`，target 的 `0.08*visual_cue` 不可观测。

---

## 2. P0-2：v2 最终 expert norm

**上游依据**：
- `configuration_lingbot_vla.py:40` `final_norm_adanorm=False`（默认，robotwin 未覆盖）；
- `replace_lnorm_with_adanorm` 在 `False` 时只替换 `Qwen2RMSNorm`，最终
  `FixQwen2RMSNorm` 保持普通 norm；
- `modeling_lingbot_vla.py:577-580` 单参数调用最终 norm。

**修改**：

1. `learn_lingbot_vla_v2/tinyvla2/config.py`
```python
adanorm_time: bool = True
final_norm_adanorm: bool = False
```

2. `learn_lingbot_vla_v2/tinyvla2/model.py`
```python
if cfg.adanorm_time and cfg.final_norm_adanorm:
    self.exp_norm = AdaRMSNorm(cfg.expert_hidden, cfg.expert_hidden, cfg.rms_norm_eps)
else:
    self.exp_norm = RMSNorm(cfg.expert_hidden, cfg.rms_norm_eps)
```
前向（训练与推理两处）：
```python
exp_x = (self.exp_norm(exp_x, time_emb)
         if <flag> else self.exp_norm(exp_x))
```

**参数量变化**：19.61M → 19.53M（去掉最终 norm 的 `gamma/beta`）。

---

## 3. P1/P2：文档与注释

| 文件 | 修改 |
|---|---|
| `learn_lingbot_vla_v2/README.md` | §1 v2 视觉维度改为 patch16/1536/51/225/276；§2 `padded_dim=30`、effector `[28:30]`、mask `F×25`；§3.1 头数 32；§0 v1 max dims 75；`bounds_99` 行为改正；`AdaRMSNorm` 初始化说明改正 |
| `learn_lingbot_vla_v2/tinyvla2/config.py` | joint_layout → `[(0,12),(14,0),(28,2)]`；归一化/动作维度表改正 |
| `learn_lingbot_vla_v2/tinyvla2/data.py` | v1 max dims 32→75；v1/v2 `bounds_99` 行为改正 |
| `learn_lingbot_vla_v2/tinyvla2/verify_dims.py` | `v1 是 75`；归一化对照行改正 |
| `learn_lingbot_vla/README.md` | `(B,50,32)`→`(B,50,75)`、`14/32`→`14/75`、padding `14~31`→`14~74`、`state (B,32)`→`(B,75)` |
| `learn_lingbot_vla/tinyvla/config.py` | joint_layout padding 说明 32→75；`proj_width` 返回 `expert_hidden`（原为字符串） |
| `learn_lingbot_vla/tinyvla/train.py` | padding 维 `14~31`→`14~74`、18→61 |
| `learn_lingbot_vla_v2/tinyvla2/model.py` | `AdaRMSNorm` docstring：说明上游实际为全零初始化 |

---

## 4. 回归验证

```
learn_lingbot_vla       verify_dims        ✅
learn_lingbot_vla       regression         ✅ 10/10
learn_lingbot_vla       mechanism_check    ✅
learn_lingbot_vla_v2    verify_dims        ✅
learn_lingbot_vla_v2    regression         ✅ 10/10
learn_lingbot_vla_v2    mechanism_check    ✅
learn_lingbot_vla_v2    moe_check          ✅
```

运行环境：`~/miniforge3/envs/lerobot/bin/python`（torch 2.11.0+cu130）。
