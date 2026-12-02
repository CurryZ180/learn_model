"""TinyVLA2 训练循环：对应上游 v2 的 `tasks/vla/train_*.py`。

v2 相对 v1 训练层面的差异
========================
1. **优化器 muon**（v1 是 adamw）。本实现提供 muon 的简化版：
   momentum + Newton-Schulz 正交化的思路，针对 2D 权重矩阵。
2. **MoE 辅助损失**：总损失 = flow matching loss + router_z_loss + 序列均衡损失。
   上游用 `router_z_loss_coeff: 1e-4`、`sequence_wise_loss_coeff: 1e-3`。
3. **MoE 监控**：`moe_monitor_interval` 定期打印各专家负载，观察是否坍缩。
4. lr 用 cosine 衰减 + lr_min（v1 是 constant）。
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import torch

from .config import TinyVLA2Config, build_config, limit_threads
from .data import SyntheticVLADatasetV2, collate
from .model import TinyVLA2, count_params, expert_param_breakdown


# ==========================================================================
# 优化器：v2 用 muon，这里给一个可跑的简化实现
# ==========================================================================
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Newton-Schulz 迭代求近似正交化矩阵（muon 的核心算子）。

    对应上游 `lingbotvla/optim` 里的 muon 实现思路：
    把梯度的奇异值都推向 1，从而让更新步长在各方向上均衡。
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    if X.size(0) > X.size(1):
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """简化版 muon：2D 参数走 Newton-Schulz 正交化，其余走 AdamW 风格。

    上游配置：`optimizer: muon`，学习率 1e-4，cosine 衰减到 5e-5。
    """

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.95, weight_decay: float = 0.01):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                # 【第八阶段修复 T3】上游 muon_nesterov=True（robotwin_dist_muon.yaml:71，
                # optimizer.py:311 默认 True）：muon.py:380-384
                #     buf.lerp_(grad, 1-momentum)
                #     update = grad.lerp(buf, momentum)     ← Nesterov
                # 等价展开：buf = momentum*buf + (1-momentum)*grad;
                #           update = momentum*update_buf + (1-momentum)*grad
                prev = buf.clone()
                buf.lerp_(g, 1 - mom)
                if g.ndim == 2 and min(g.shape) >= 8:
                    # 2D 且不太小的矩阵：Newton-Schulz 正交化更新
                    # 【第七阶段审计 P23】上游默认 adjust_lr_fn="match_rms_adamw"
                    #   （lingbotvla/optim/muon.py:44-56；dist_muon.py:270 传入）
                    #   scale = lr * 0.2 * sqrt(max(fan_out, fan_in))
                    # 教学版此前用的是 "original" 模式 scale = sqrt(fan_out/fan_in)，
                    # 两者不同，属实现偏差，已按上游改正。
                    fan_out, fan_in = g.shape[0], g.shape[1]
                    # Nesterov: update = momentum*buf + (1-momentum)*grad
                    nes = mom * buf + (1 - mom) * g
                    update = zeropower_via_newtonschulz5(nes) * (
                        0.2 * max(fan_out, fan_in) ** 0.5)
                else:
                    update = buf
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
        return loss


def build_optimizer(model: torch.nn.Module, lr: float, name: str = "muon"):
    """按参数类型分组：2D 权重用 muon 语义，向量/标量用 AdamW。

    【第八阶段修复 T2】此前返回 `opts` 与 `opt_list` **两套独立 optimizer**，
    `opts` 从未被使用，白白多分配一份 momentum buffer。现在只构造一次。
    【第八阶段修复 T4】weight_decay 改为 0（上游 arguments.py:270-272 默认 0，
    robotwin yaml 未覆盖；之前写成 0.01 引入上游没有的 L2）。
    """
    matrix, vector = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (matrix if p.ndim >= 2 else vector).append(p)
    if name == "muon":
        return [Muon(matrix, lr=lr, weight_decay=0.0),
                torch.optim.AdamW(vector, lr=lr, weight_decay=0.0)]
    opt = torch.optim.AdamW(list(model.parameters()), lr=lr, weight_decay=0.0)
    return [opt]


# ==========================================================================
# 损失
# ==========================================================================
def compute_loss(model: TinyVLA2, batch: dict, loss_type: str = "l1"):
    """复刻上游 v2 的 loss 归约：joint_mask 挑真实维 + MoE 辅助损失。

    上游 v2 `modeling_lingbot_vla_v2.py`:
        losses = losses[joint_mask.unsqueeze(1).expand(...)]  (若有 joint_mask)
        loss_vla = losses.mean()
        total = loss_vla + depth_loss + moe_aux
    """
    losses, aux = model(
        batch["images"], batch["img_masks"], batch["state"],
        batch["lang_tokens"], batch["lang_masks"], batch["actions"],
        loss_type=loss_type,
    )
    jm = batch.get("joint_mask")
    if jm is not None:
        # 【审计修正 P5】严格复刻上游 v2 的 3D 掩码归约
        # （modeling_lingbot_vla_v2.py:1291-1300）：
        #     assert len(joint_mask.shape) == 3          # (B, chunk, dim)
        #     masked_losses = losses * joint_mask
        #     loss_vla = masked_losses.sum() / joint_mask.sum().clamp(min=1)
        # 注意是**逐元素相乘**后按有效元素数归一，不是布尔索引后 mean。
        # 两者在 mask 全为 0/1 时数值相同，但实现口径与原版一致。
        assert jm.dim() == 3, f"joint_mask 应为 3D (B,chunk,dim)，got {tuple(jm.shape)}"
        jm = jm.to(losses.dtype)
        masked = losses * jm
        loss = masked.sum() / jm.sum().clamp(min=1)
    else:
        loss = losses.mean()
    return loss, losses, aux


def moe_load_stats(model: TinyVLA2) -> dict:
    """统计各专家被路由到的次数，用于检测专家坍缩。

    上游有 `moe_monitor_interval` 做同类监控。健康的 MoE 应该负载接近均匀；
    如果某个专家长期 0 token（"饿死"），说明路由或 lr 有问题。
    """
    counts = Counter()
    for blk in model.blocks:
        ffn = getattr(blk, "exp_ffn", None)
        gate = getattr(ffn, "gate", None)
        if gate is None:
            continue
        # 用 gate 权重的行范数作为"活跃度"的粗代理：
        # 真正统计需要在前向时记录，这里用权重统计更轻量
        w = gate.weight.detach()
        counts["experts"] = w.shape[0]
        # 各专家的范数离散度（越大说明路由越偏科）
        norms = w.norm(dim=1)
        counts["norm_std"] = float(norms.std().item())
        counts["norm_mean"] = float(norms.mean().item())
    return dict(counts)


@torch.no_grad()
def evaluate(model: TinyVLA2, ds, cfg: TinyVLA2Config, num_batches: int = 4):
    model.eval()
    tot_l, tot_e, n = 0.0, 0.0, 0
    for i in range(num_batches):
        batch = collate([ds[(i * cfg.batch_size + j) % len(ds)] for j in range(cfg.batch_size)])
        loss, _, _ = compute_loss(model, batch)
        tot_l += loss.item()
        pred = model.sample_actions(batch["images"], batch["img_masks"], batch["state"],
                                    batch["lang_tokens"], batch["lang_masks"])
        # joint_mask 现在是 3D (B,chunk,dim)；取第 0 步的 2D 视图即可
        jm = batch["joint_mask"][0, 0].bool()
        tot_e += (pred[:, :, jm] - batch["actions"][:, :, jm]).abs().mean().item()
        n += 1
    model.train()
    return tot_l / n, tot_e / n


def train(preset: str = "tiny", steps: int | None = None, batch_size: int | None = None,
          lr: float | None = None, optimizer: str = "muon", out_dir: str | Path = "runs/v2",
          device: str = "cpu", log_every: int = 50, seed: int = 0, moe_monitor_interval: int = 100):
    limit_threads(8)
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

    ds = SyntheticVLADatasetV2(cfg, num_samples=256, seed=seed)
    ds.save_norm_stats(out / "norm_stats.json")
    it = ds[0]
    print(f"[data] images={tuple(it['images'].shape)} state={tuple(it['state'].shape)} "
          f"actions={tuple(it['actions'].shape)}")

    model = TinyVLA2(cfg).to(device)
    bd = expert_param_breakdown(model)
    print(f"[model] 总参数={count_params(model)/1e6:.2f}M  MoE-FFN 占 {bd['moe_ratio']*100:.1f}%")
    print(f"[model] use_moe={cfg.use_moe} experts={cfg.token_num_experts} top_k={cfg.token_top_k} "
          f"router={cfg.router_activation}")
    print(f"[model] vlm_causal={cfg.vlm_causal} adanorm_time={cfg.adanorm_time}")
    print(f"[model] vlm {cfg.vlm_num_heads}头 / expert {cfg.action_num_attention_heads}头（v2 拆开了）")

    opt_list = build_optimizer(model, cfg.lr, optimizer)
    # 【第八阶段修复 T1】上游用 CombinedOptimizer 把多个内层 optimizer 当作一个，
    # 其 param_groups 汇总所有内层组（optim/optimizer.py:203-208），
    # 因此 LR 调度器覆盖**全部**参数组。之前只对 opt_list[0]（Muon 组）建调度器，
    # 导致所有 1D 参数（norm/bias）的 lr 恒为初值、不随 cosine 衰减。
    # 这里对每个内层 optimizer 各建一个同参数调度器，等价于上游语义。
    # 【第八阶段修复】上游 lr_warmup_ratio 默认 0（arguments.py:359-362），
    # 之前教学版自造了 5% warmup，已移除。
    lr_min = cfg.lr * 0.5      # robotwin: lr 1e-4 -> lr_min 5e-5
    import math
    def lr_lambda(step):
        prog = min(1.0, step / max(1, cfg.max_steps))
        return lr_min / cfg.lr + (1 - lr_min / cfg.lr) * 0.5 * (1 + math.cos(math.pi * prog))
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opt_list]

    loss_file = out / "loss.jsonl"
    loss_file.unlink(missing_ok=True)
    model.train()
    t0 = time.time()
    running, history = [], []

    for step in range(1, cfg.max_steps + 1):
        idx = [(step * cfg.batch_size + j) % len(ds) for j in range(cfg.batch_size)]
        batch = {k: v.to(device) for k, v in collate([ds[i] for i in idx]).items()}

        ts = time.time()
        loss, _, aux = compute_loss(model, batch)
        total = loss + aux
        total.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        for o in opt_list:
            o.step()
        for sch in schedulers:
            sch.step()
        for o in opt_list:
            o.zero_grad()

        dt = time.time() - ts
        running.append(loss.item())

        if step % log_every == 0 or step == 1:
            recent = sum(running[-log_every:]) / len(running[-log_every:])
            cur_lr = schedulers[0].get_last_lr()[0]
            rec = {"step": step, "loss": round(recent, 4), "aux": round(aux.item(), 6),
                   "grad_norm": round(grad_norm, 4), "lr": cur_lr, "step_time": round(dt, 3)}
            history.append(rec)
            with open(loss_file, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"step {step:>4}/{cfg.max_steps}  loss {recent:.4f}  aux {aux.item():.5f}  "
                  f"gn {grad_norm:.3f}  lr {cur_lr:.2e}  {dt*1000:.0f}ms")

        if cfg.use_moe and moe_monitor_interval and step % moe_monitor_interval == 0:
            st = moe_load_stats(model)
            print(f"  [moe] experts={st.get('experts')} gate_norm_mean={st.get('norm_mean',0):.4f} "
                  f"std={st.get('norm_std',0):.4f}")

    elapsed = time.time() - t0
    print("\n[eval] Euler 去噪采样评估 ...")
    ev_loss, ev_err = evaluate(model, ds, cfg)
    print(f"[eval] 单步 L1={ev_loss:.4f}  采样动作 MAE={ev_err:.4f}（归一化空间，仅真实维）")

    ckpt = out / "tinyvla2.pt"
    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, ckpt)
    print(f"[save] {ckpt}")

    summary = {
        "version": "v2",
        "preset": preset,
        "steps": cfg.max_steps,
        "optimizer": optimizer,
        "params": count_params(model),
        "moe_ffn_params": bd["moe_ffn"],
        "total_seconds": round(elapsed, 2),
        "sec_per_step": round(elapsed / cfg.max_steps, 4),
        "final_loss": round(sum(running[-20:]) / len(running[-20:]), 4),
        "eval_l1_loss": round(ev_loss, 4),
        "eval_action_mae": round(ev_err, 4),
        "dims": {
            "prefix_len": cfg.prefix_len, "suffix_len": cfg.suffix_len,
            "total_seq_len": cfg.total_seq_len, "tokens_per_camera": cfg.tokens_per_camera,
            "patch_flat_dim": cfg.patch_flat_dim,
            "max_state_dim": cfg.max_state_dim, "max_action_dim": cfg.max_action_dim,
            "padded_dim": cfg.padded_dim, "real_action_dim": cfg.real_action_dim,
        },
        "v2_features": {
            "use_moe": cfg.use_moe, "token_num_experts": cfg.token_num_experts,
            "token_top_k": cfg.token_top_k, "router_activation": cfg.router_activation,
            "vlm_causal": cfg.vlm_causal, "adanorm_time": cfg.adanorm_time,
            "vlm_heads": cfg.vlm_num_heads, "expert_heads": cfg.action_num_attention_heads,
            "norm_type": "bounds_99_woclip",
        },
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n===== 摘要 =====")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return model, summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="TinyVLA2 教学版训练（对应 LingBot-VLA v2）")
    p.add_argument("--preset", default="tiny", choices=["tiny", "match_dims"])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    p.add_argument("--out", default="runs/v2")
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()
    train(preset=args.preset, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
          optimizer=args.optimizer, out_dir=args.out, log_every=args.log_every)
