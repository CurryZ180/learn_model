"""TinyVLA 训练循环：对应上游 `tasks/vla/train_lingbotvla.py`。

上游训练脚本做了什么（精简掉 FSDP/分布式/深度分支后）
------------------------------------------------------
1. build_foundation_model   构建 FlowMatching
2. build_processor/tokenizer、VLADataset、build_dataloader
3. build_optimizer + build_lr_scheduler
4. 每个 micro-batch:
       loss, vla_loss, ... = model(**micro_batch)
       loss = loss / len(micro_batches)   ← 梯度累积时先除
       loss.backward()
5. clip_grad_norm_ → optimizer.step() → lr_scheduler.step() → zero_grad()
6. 记录 loss / grad_norm / lr / step_time 到 tensorboard + loss.jsonl
7. 按 save_steps 存 DCP checkpoint，支持 enable_resume 自动续训

本文件保留 1/3/4/5/6/7 的全部骨架，只把并行与深度对齐去掉。
关键实现在 `vla_loss`：它复刻上游 Model.forward 的 joint_mask 掩码 →
只对真实动作维度求平均。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .config import TinyVLAConfig, build_config, limit_threads
from .data import SyntheticVLADataset, collate
from .model import TinyVLA, count_params


def compute_loss(model: TinyVLA, batch: dict, loss_type: str = "l1"):
    """单步前向 + loss 归约，复刻上游 LingBotVLA.forward 的掩码逻辑。

    上游 LingBotVLA.forward：
        if joint_mask is not None:
            losses = losses[joint_mask.unsqueeze(1).expand(-1, losses.size(1), -1)]
        else:
            losses = losses[:, :, :action_dim]
        loss_vla = losses.mean()

    即：**只在真实动作维度上取平均**，padding 维（14~31）不参与 loss。
    这一点很关键——否则 padding 的 18 个零会让 loss 看起来"虚低"。
    """
    losses = model(
        images=batch["images"],
        img_masks=batch["img_masks"],
        state=batch["state"],
        lang_tokens=batch["lang_tokens"],
        lang_masks=batch["lang_masks"],
        actions=batch["actions"],
        loss_type=loss_type,
    )   # (b, chunk_size, max_action_dim)

    joint_mask = batch.get("joint_mask")
    if joint_mask is not None:
        # joint_mask (b, D) → (b, chunk, D) 后按布尔索引挑出真实维
        mask = joint_mask.unsqueeze(1).expand(-1, losses.size(1), -1)
        losses = losses[mask]
    loss = losses.mean()
    return loss, losses


@torch.no_grad()
def evaluate(model: TinyVLA, dataset: SyntheticVLADataset, cfg: TinyVLAConfig, num_batches: int = 4):
    """验证：返回 L1 loss 与「预测动作 vs 真值动作」的平均误差。

    注意这里评估的是 **去噪后的动作**（sample_actions），而不是单步损失，
    这才反映真实推理效果——与上游 open_loop_eval.py 的思路一致。
    """
    model.eval()
    total_loss, total_err, n = 0.0, 0.0, 0
    for i in range(num_batches):
        batch = collate([dataset[(i * cfg.batch_size + j) % len(dataset)] for j in range(cfg.batch_size)])
        loss, _ = compute_loss(model, batch)
        total_loss += loss.item()

        pred = model.sample_actions(
            batch["images"], batch["img_masks"], batch["state"],
            batch["lang_tokens"], batch["lang_masks"],
        )   # (b, 50, 32) 归一化空间
        # 【第八阶段修复】必须用 joint_mask 挑真实维，不能切连续前缀 [0:d]。
        # robotwin 的真实维是 [0:12] ∪ [14:16]，[12:14] 是 arm padding；
        # 切 [0:14] 会把 2 个 pad 维算进误差、把 2 个真实 effector 维排除。
        jm = batch.get("joint_mask")
        if jm is not None:
            m_ = jm.unsqueeze(1).expand(-1, pred.size(1), -1).to(pred.dtype)
            err = ((pred - batch["actions"]).abs() * m_).sum() / m_.sum().clamp(min=1)
        else:
            d = cfg.real_action_dim
            err = (pred[:, :, :d] - batch["actions"][:, :, :d]).abs().mean()
        total_err += err.item()
        n += 1
    model.train()
    return total_loss / n, total_err / n


def train(
    preset: str = "tiny",
    steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    out_dir: str | Path = "runs/tiny",
    device: str = "cpu",
    log_every: int = 20,
    seed: int = 0,
):
    limit_threads(8)          # 避免 CPU 过度订阅（见 config.limit_threads 注释）
    cfg = build_config(preset)
    if steps is not None:
        cfg.max_steps = steps
    if batch_size is not None:
        cfg.batch_size = batch_size
    if lr is not None:
        cfg.lr = lr

    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1) 数据（对应上游 build_dataloader）----
    ds = SyntheticVLADataset(cfg, num_samples=256, seed=seed)
    print(f"[data] 样本数={len(ds)} 图像={tuple(ds[0]['images'].shape)} "
          f"state={tuple(ds[0]['state'].shape)} actions={tuple(ds[0]['actions'].shape)} "
          f"lang={tuple(ds[0]['lang_tokens'].shape)}")
    ds.save_norm_stats(out / "norm_stats.json")

    # ---- 2) 模型 ----
    model = TinyVLA(cfg).to(device)
    print(f"[model] 参数量={count_params(model)/1e6:.2f}M  "
          f"prefix={cfg.prefix_len} suffix={cfg.suffix_len} 总长={cfg.total_seq_len}")

    # ---- 3) 优化器（【第八阶段修复】与上游一致：单组、统一 lr、无 vit 分组）----
    # 上游 tasks/vla/train_lingbotvla.py 的 get_param_groups 定义了但**从未被调用**，
    # build_optimizer 对所有参数使用同一 lr、weight_decay=1e-2（optim/optimizer.py:134-140）。
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    # ---- 4) lr 调度（上游 robotwin 配置 constant，lr_warmup_ratio 默认 0）----
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)

    loss_file = out / "loss.jsonl"
    loss_file.unlink(missing_ok=True)

    model.train()
    t0 = time.time()
    running = []
    history = []

    for step in range(1, cfg.max_steps + 1):
        # 取 batch（对应上游 next(data_iterator)）
        idx = [(step * cfg.batch_size + j) % len(ds) for j in range(cfg.batch_size)]
        batch = collate([ds[i] for i in idx])
        batch = {k: v.to(device) for k, v in batch.items()}

        ts = time.time()
        loss, _ = compute_loss(model, batch)
        loss.backward()

        # 上游：clip_grad_norm_ 后再 step
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        dt = time.time() - ts
        running.append(loss.item())

        if step % log_every == 0 or step == 1:
            recent = sum(running[-log_every:]) / len(running[-log_every:])
            cur_lr = max(scheduler.get_last_lr())
            rec = {
                "step": step,
                "loss": round(recent, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": cur_lr,
                "step_time": round(dt, 3),
            }
            history.append(rec)
            with open(loss_file, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"step {step:>4}/{cfg.max_steps}  loss {recent:.4f}  "
                  f"grad_norm {grad_norm:.3f}  lr {cur_lr:.2e}  {dt*1000:.0f}ms")

    elapsed = time.time() - t0

    # ---- 5) 评估 ----
    print("\n[eval] 用 Euler 10 步采样评估去噪后的动作误差 ...")
    ev_loss, ev_err = evaluate(model, ds, cfg)
    print(f"[eval] 单步 L1 loss={ev_loss:.4f}  采样动作 MAE={ev_err:.4f} (归一化空间)")

    # ---- 6) 保存（对应上游 save_model_weights）----
    ckpt = out / "tinyvla.pt"
    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt)
    print(f"[save] {ckpt}")

    summary = {
        "preset": preset,
        "steps": cfg.max_steps,
        "batch_size": cfg.batch_size,
        "params": count_params(model),
        "total_seconds": round(elapsed, 2),
        "sec_per_step": round(elapsed / cfg.max_steps, 4),
        "final_loss": round(sum(running[-20:]) / len(running[-20:]), 4),
        "eval_l1_loss": round(ev_loss, 4),
        "eval_action_mae": round(ev_err, 4),
        "dims": {
            "prefix_len": cfg.prefix_len,
            "suffix_len": cfg.suffix_len,
            "total_seq_len": cfg.total_seq_len,
            "tokens_per_camera": cfg.tokens_per_camera,
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n===== 摘要 =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return model, summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="TinyVLA 教学版训练")
    p.add_argument("--preset", default="tiny", choices=["tiny", "match_dims"])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--out", default="runs/tiny")
    p.add_argument("--device", default="cpu")
    p.add_argument("--log-every", type=int, default=20)
    args = p.parse_args()

    train(
        preset=args.preset, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, out_dir=args.out, device=args.device, log_every=args.log_every,
    )
