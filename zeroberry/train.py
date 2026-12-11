"""Rung 1 training loop for encode-once Q(s, a) crossword Transformer (outcome-only WDL + spread)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from zeroberry._lib import Policy, repo_root
from zeroberry.env import GameContext
from zeroberry.eval import VAL_SEED, evaluate_python_policy_paired_csr
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import (
    ModelConfig,
    ZeroBerryQNet,
    compute_opp_reply_score_loss,
    compute_spatial_aux_losses,
    encode_bonus_types,
    get_transpose_sq_perm,
    transpose_batch_torch,
)
from zeroberry.replay import InMemoryReplayDataset


def git_short_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
                cwd=str(repo_root()),
            ).strip()
        )
    except Exception:
        return "unknown"


def init_wandb_safe(
    run_id: str,
    config: dict[str, Any],
    tags: list[str] | None = None,
    enabled: bool = True,
) -> Any | None:
    """Initialize W&B by reading ~/wb-key at runtime without ever printing or logging the key."""
    if not enabled:
        return None
    try:
        import wandb

        key_path = Path("~/wb-key").expanduser()
        if key_path.exists():
            key = key_path.read_text().strip()
            if key:
                os.environ["WANDB_API_KEY"] = key
                wandb.login(key=key, relogin=True)
        run = wandb.init(
            project="zeroberry",
            name=run_id,
            config=config,
            tags=tags or [],
            reinit="finish_previous",
        )
        return run
    except Exception as e:
        print(f"[warn] W&B init failed ({type(e).__name__}: {e}); continuing with local logging only.", flush=True)
        return None


def append_run_index(entry: dict[str, Any]) -> None:
    """Append a single canonical JSON line to `runs/index.jsonl`."""
    idx_path = repo_root() / "runs" / "index.jsonl"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with idx_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()


@dataclass
class TrainConfig:
    run_id: str
    gen: int
    rung: int = 1
    parent_run: str | None = None
    shard_paths: tuple[str, ...] = ()
    init_checkpoint: str | None = None
    max_samples: int | None = None
    batch_size: int = 1024
    epochs: float = 2.0
    max_steps: int | None = None
    lr: float = 6e-4
    min_lr: float = 3e-5
    warmup_frac: float = 0.05
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    spread_weight: float = 0.25
    spread_beta: float = 0.5
    ema_decay: float = 0.0
    transpose_aug: bool = False
    use_spatial_aux: bool = False
    use_opp_reply_aux: bool = False
    opp_reply_target_ratio: float = 0.15
    aux_target_ratio: float = 0.15
    aux_balance_every: int = 100
    aux_warmup_steps: int = 50
    aux_weight_ema: float = 0.85
    aux_weight_min: float = 1e-3
    aux_weight_max: float = 25.0
    use_bf16: bool = True
    use_compile: bool = True
    seed: int = 1337
    log_every: int = 50
    eval_every: int = 0       # 0 -> auto (4 evals per run at 25/50/75/100%)
    eval_val_pairs: int = 500
    eval_batch_size: int = 256
    eval_num_threads: int = 20
    rank_mode: str = "wp"
    hybrid_bag_threshold: int = 7
    tta_transpose_eval: bool = False
    use_wandb: bool = True
    wandb_tags: tuple[str, ...] = ("rung1",)
    device: str = "cuda"


@dataclass
class TrainResult:
    run_id: str
    run_dir: Path
    ckpt_dir: Path
    final_ckpt: Path
    best_ckpt: Path
    milestone_ckpts: dict[str, Path]
    total_steps: int
    elapsed_sec: float
    best_val_wr_hasty: float
    last_loss: float
    last_wdl_loss: float
    last_spread_loss: float


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _save_checkpoint(
    path: Path,
    model: ZeroBerryQNet,
    cfg: TrainConfig,
    step: int,
    metrics: dict[str, Any] | None = None,
    state_dict: dict[str, torch.Tensor] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    sd = model.state_dict() if state_dict is None else state_dict
    torch.save(
        {
            "run_id": cfg.run_id,
            "rung": cfg.rung,
            "gen": cfg.gen,
            "step": int(step),
            "git_sha": git_short_sha(),
            "model_config": model.config.to_dict(),
            "model_state_dict": sd,
            "train_config": asdict(cfg),
            "metrics": metrics or {},
        },
        tmp,
    )
    tmp.replace(path)


class _ModelEMA:
    """Exponential moving average of model weights for variance-reduced MC Q-learning."""

    def __init__(self, model: ZeroBerryQNet, decay: float) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: ZeroBerryQNet, step: int) -> None:
        # Ramp decay early so EMA tracks quickly during warmup
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        one_minus_d = 1.0 - d
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.mul_(d).add_(v.detach().float(), alpha=one_minus_d)
            else:
                s.copy_(v.detach())

    def apply_to(self, target_model: ZeroBerryQNet) -> None:
        target_model.load_state_dict(
            {
                k: v.to(dtype=p.dtype) if p.is_floating_point() else v
                for (k, p), v in zip(target_model.state_dict().items(), self.shadow.values())
            }
        )

    def state_dict_for_model(self, model: ZeroBerryQNet) -> dict[str, torch.Tensor]:
        return {
            k: self.shadow[k].to(dtype=p.dtype) if p.is_floating_point() else self.shadow[k]
            for k, p in model.state_dict().items()
        }


def train_qnet(
    cfg: TrainConfig,
    model_cfg: ModelConfig | None = None,
    ctx: GameContext | None = None,
) -> TrainResult:
    """Train ZeroBerryQNet on replay shards with outcome-only WDL + spread supervision."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    own_ctx = ctx is None
    if ctx is None:
        ctx = GameContext(lexicon="NWL23", use_wmp=True, use_rit=False)

    run_dir = repo_root() / "runs" / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = repo_root() / "artifacts" / "checkpoints" / cfg.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mcfg = model_cfg or ModelConfig()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    model = ZeroBerryQNet(
        config=mcfg,
        bonus_types=bonus_types,
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    ).to(device)

    if cfg.init_checkpoint is not None:
        init_payload = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=False)
        incompat = model.load_state_dict(init_payload["model_state_dict"], strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in init_checkpoint: {incompat.unexpected_keys}")
        bad_missing = [
            k
            for k in incompat.missing_keys
            if not (k.startswith("spatial_aux_head.") or k.startswith("opp_reply_score_head."))
        ]
        if bad_missing:
            raise RuntimeError(f"Missing non-aux keys in init_checkpoint: {bad_missing}")
        print(
            f"[train] Loaded initial weights from {cfg.init_checkpoint} "
            f"(missing aux keys={len(incompat.missing_keys)})",
            flush=True,
        )

    print(
        f"[train] {cfg.run_id}: {model.num_parameters:,} params on {device} (bf16={use_bf16})",
        flush=True,
    )

    t_load0 = time.perf_counter()
    dataset = InMemoryReplayDataset(
        list(cfg.shard_paths),
        max_samples=cfg.max_samples,
        include_rung2_masks=bool(cfg.use_spatial_aux or cfg.use_opp_reply_aux),
        device=device if device.type == "cuda" else None,
        subsample_seed=cfg.seed,
    )
    n_samples = len(dataset)
    print(
        f"[train] Loaded {n_samples:,} samples from {len(cfg.shard_paths)} shards "
        f"(gpu_resident={device.type == 'cuda'}) in {time.perf_counter() - t_load0:.2f}s",
        flush=True,
    )

    steps_per_epoch = max(n_samples // cfg.batch_size, 1)
    total_steps = (
        int(cfg.max_steps)
        if cfg.max_steps is not None
        else max(int(round(steps_per_epoch * cfg.epochs)), 1)
    )
    warmup_steps = int(round(total_steps * cfg.warmup_frac))
    eval_every = (
        int(cfg.eval_every)
        if cfg.eval_every > 0
        else max(total_steps // 4, 1)
    )

    # Milestone steps at 25%, 50%, 100%
    milestone_map = {
        max(1, int(round(total_steps * 0.25))): "25pct",
        max(1, int(round(total_steps * 0.50))): "50pct",
        total_steps: "final",
    }

    # Write canonical config.yaml
    full_cfg = {
        "train": asdict(cfg),
        "model": mcfg.to_dict(),
        "derived": {
            "num_parameters": model.num_parameters,
            "num_samples": n_samples,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "eval_every": eval_every,
            "git_sha": git_short_sha(),
        },
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(full_cfg, sort_keys=False))

    wb_run = init_wandb_safe(
        run_id=cfg.run_id,
        config=full_cfg,
        tags=list(cfg.wandb_tags) + [f"gen{cfg.gen}"],
        enabled=cfg.use_wandb,
    )

    # Separate weight decay: no decay on biases & LayerNorm/Embedding weights
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "ln" in name or "emb" in name or "cls_base" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    metrics_path = run_dir / "metrics.jsonl"
    metrics_f = metrics_path.open("w", encoding="utf-8")

    gen_torch = torch.Generator(device=device)
    gen_torch.manual_seed(cfg.seed)
    perm = torch.randperm(n_samples, generator=gen_torch, device=device)
    cursor = 0

    best_val_wr = -1.0
    best_ckpt = ckpt_dir / "ckpt_best.pt"
    final_ckpt = ckpt_dir / "ckpt_final.pt"
    milestone_ckpts: dict[str, Path] = {}

    t_start = time.perf_counter()
    t_win = t_start
    steps_in_win = 0
    clipped_in_win = 0
    last_loss = 0.0
    last_wdl = 0.0
    last_sp = 0.0

    # Shared representation weight just before the WDL / spread heads split
    shared_probe_param = model.q_fc2.weight
    # Shared trunk anchor weight for Rung 2 spatial aux vs. primary gradient-norm balancing
    trunk_probe_param = model.blocks[-1].fc2.weight
    ema = _ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None
    eval_model: ZeroBerryQNet | None = None
    if ema is not None:
        eval_model = ZeroBerryQNet(
            config=mcfg,
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        ).to(device)
        eval_model.eval()

    use_aux = bool(cfg.use_spatial_aux and mcfg.use_spatial_aux)
    if cfg.use_spatial_aux != mcfg.use_spatial_aux:
        raise ValueError(
            f"TrainConfig.use_spatial_aux ({cfg.use_spatial_aux}) != "
            f"ModelConfig.use_spatial_aux ({mcfg.use_spatial_aux})"
        )
    use_opp_aux = bool(cfg.use_opp_reply_aux and mcfg.use_opp_reply_aux)
    if cfg.use_opp_reply_aux != mcfg.use_opp_reply_aux:
        raise ValueError(
            f"TrainConfig.use_opp_reply_aux ({cfg.use_opp_reply_aux}) != "
            f"ModelConfig.use_opp_reply_aux ({mcfg.use_opp_reply_aux})"
        )
    aux_weights = [0.5, 0.5, 0.5, 0.5]
    aux_ratios = [0.0, 0.0, 0.0, 0.0]
    aux_balanced_once = False
    opp_reply_weight = 0.25
    opp_reply_ratio = 0.0
    opp_reply_balanced_once = False
    sq_perm = get_transpose_sq_perm(device) if cfg.transpose_aug else None
    if sq_perm is not None and not torch.equal(model.bonus_types[sq_perm], model.bonus_types):
        raise ValueError("transpose_aug=True requires a main-diagonal symmetric bonus layout")

    if use_opp_aux:
        raw_forward = model.forward_played_full_aux
    elif use_aux:
        raw_forward = model.forward_played_with_aux
    else:
        raw_forward = model.forward_played
    forward_fn = (
        torch.compile(raw_forward)
        if (cfg.use_compile and device.type == "cuda")
        else raw_forward
    )

    try:
        for step in range(1, total_steps + 1):
            if cursor + cfg.batch_size > n_samples:
                if n_samples >= cfg.batch_size:
                    perm = torch.randperm(n_samples, generator=gen_torch, device=device)
                    cursor = 0
                    idx = perm[cursor : cursor + cfg.batch_size]
                    cursor += cfg.batch_size
                else:
                    idx = torch.randint(0, n_samples, (cfg.batch_size,), generator=gen_torch, device=device)
            else:
                idx = perm[cursor : cursor + cfg.batch_size]
                cursor += cfg.batch_size

            lr = _cosine_lr(step - 1, total_steps, warmup_steps, cfg.lr, cfg.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = dataset.get_batch_tensors(idx, device=device)
            if cfg.transpose_aug:
                t_mask = torch.rand((idx.shape[0],), generator=gen_torch, device=device) < 0.5
                batch = transpose_batch_torch(batch, t_mask, sq_perm=sq_perm)
            wdl_target = batch["wdl"].long()
            spread_target = batch["spread"].float() / 100.0

            model.train()
            optimizer.zero_grad(set_to_none=True)

            do_log = (step == 1) or (step % cfg.log_every == 0) or (step == total_steps)
            do_spatial_balance = (
                use_aux
                and step >= cfg.aux_warmup_steps
                and (
                    (not aux_balanced_once)
                    or (cfg.aux_balance_every > 0 and step % cfg.aux_balance_every == 0)
                )
            )
            do_opp_balance = (
                use_opp_aux
                and step >= cfg.aux_warmup_steps
                and (
                    (not opp_reply_balanced_once)
                    or (cfg.aux_balance_every > 0 and step % cfg.aux_balance_every == 0)
                )
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                if use_opp_aux:
                    wdl_logits, spread_pred, spatial_logits, opp_reply_pred = forward_fn(batch)
                elif use_aux:
                    wdl_logits, spread_pred, spatial_logits = forward_fn(batch)
                    opp_reply_pred = None
                else:
                    wdl_logits, spread_pred = forward_fn(batch)
                    spatial_logits = None
                    opp_reply_pred = None

            wdl_loss = F.cross_entropy(wdl_logits.float(), wdl_target)
            spread_loss = F.smooth_l1_loss(
                spread_pred.float(), spread_target, beta=cfg.spread_beta
            )
            primary_loss = wdl_loss + cfg.spread_weight * spread_loss

            total_loss = primary_loss
            aux_losses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if use_aux:
                assert spatial_logits is not None
                aux_losses = compute_spatial_aux_losses(
                    spatial_logits=spatial_logits,
                    board_tiles=batch["board_tiles"],
                    my_placed_packed=batch["my_placed_mask"],
                    opp_reply_packed=batch["opp_reply_mask"],
                    has_opp_reply=batch["has_opp_reply"],
                    wdl_target=wdl_target,
                )
                if do_spatial_balance:
                    g_prim = float(
                        torch.autograd.grad(
                            primary_loss, trunk_probe_param, retain_graph=True
                        )[0]
                        .detach()
                        .float()
                        .norm()
                        .item()
                    )
                    if g_prim > 1e-8:
                        for h_i, l_h in enumerate(aux_losses):
                            g_h = float(
                                torch.autograd.grad(
                                    l_h, trunk_probe_param, retain_graph=True
                                )[0]
                                .detach()
                                .float()
                                .norm()
                                .item()
                            )
                            if g_h > 1e-8:
                                target_w = (cfg.aux_target_ratio * g_prim) / g_h
                                hi_cap = 10.0 if not aux_balanced_once else cfg.aux_weight_max
                                lo_cap = 0.05 if not aux_balanced_once else cfg.aux_weight_min
                                target_w = min(max(target_w, lo_cap), hi_cap)
                                if not aux_balanced_once:
                                    aux_weights[h_i] = target_w
                                else:
                                    aux_weights[h_i] = (
                                        cfg.aux_weight_ema * aux_weights[h_i]
                                        + (1.0 - cfg.aux_weight_ema) * target_w
                                    )
                                aux_ratios[h_i] = (aux_weights[h_i] * g_h) / g_prim
                        aux_balanced_once = True

                for w_h, l_h in zip(aux_weights, aux_losses):
                    total_loss = total_loss + w_h * l_h

            opp_reply_loss: torch.Tensor | None = None
            if use_opp_aux:
                assert opp_reply_pred is not None
                opp_reply_loss = compute_opp_reply_score_loss(
                    opp_reply_pred=opp_reply_pred,
                    opp_reply_score=batch["opp_reply_score"],
                    has_opp_reply=batch["has_opp_reply"],
                    beta=cfg.spread_beta,
                )
                if do_opp_balance:
                    g_prim_q = float(
                        torch.autograd.grad(
                            primary_loss, shared_probe_param, retain_graph=True
                        )[0]
                        .detach()
                        .float()
                        .norm()
                        .item()
                    )
                    g_opp_q = float(
                        torch.autograd.grad(
                            opp_reply_loss, shared_probe_param, retain_graph=True
                        )[0]
                        .detach()
                        .float()
                        .norm()
                        .item()
                    )
                    if g_prim_q > 1e-8 and g_opp_q > 1e-8:
                        target_w = (cfg.opp_reply_target_ratio * g_prim_q) / g_opp_q
                        hi_cap = 5.0 if not opp_reply_balanced_once else cfg.aux_weight_max
                        lo_cap = 0.02 if not opp_reply_balanced_once else cfg.aux_weight_min
                        target_w = min(max(target_w, lo_cap), hi_cap)
                        if not opp_reply_balanced_once:
                            opp_reply_weight = target_w
                        else:
                            opp_reply_weight = (
                                cfg.aux_weight_ema * opp_reply_weight
                                + (1.0 - cfg.aux_weight_ema) * target_w
                            )
                        opp_reply_ratio = (opp_reply_weight * g_opp_q) / g_prim_q
                    opp_reply_balanced_once = True
                total_loss = total_loss + opp_reply_weight * opp_reply_loss

            grad_norm_wdl = None
            grad_norm_spread = None
            if do_log:
                g_w = torch.autograd.grad(
                    wdl_loss, shared_probe_param, retain_graph=True
                )[0]
                g_s = torch.autograd.grad(
                    cfg.spread_weight * spread_loss,
                    shared_probe_param,
                    retain_graph=True,
                )[0]
                grad_norm_wdl = float(g_w.detach().float().norm().item())
                grad_norm_spread = float(g_s.detach().float().norm().item())

            total_loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model, step)

            steps_in_win += 1

            rec: dict[str, Any] | None = None
            if do_log:
                # Sync GPU scalars ONLY on logging steps (zero per-step stalls)
                last_loss = float(total_loss.detach().item())
                last_wdl = float(wdl_loss.detach().item())
                last_sp = float(spread_loss.detach().item())
                grad_norm_total = float(grad_norm_t.detach().item())
                if grad_norm_total > cfg.grad_clip:
                    clipped_in_win += 1

                now = time.perf_counter()
                dt_win = max(now - t_win, 1e-6)
                sps = steps_in_win / dt_win
                t_win = now
                steps_in_win = 0

                with torch.no_grad():
                    probs = F.softmax(wdl_logits.float(), dim=-1)
                    pred_wp = probs[:, 2] + 0.5 * probs[:, 1]
                    true_wp = (wdl_target == 2).float() + 0.5 * (wdl_target == 1).float()
                    brier = float(((pred_wp - true_wp) ** 2).mean().item())
                    sp_mae = float((spread_pred.float() * 100.0 - batch["spread"].float()).abs().mean().item())

                rec = {
                    "step": step,
                    "wall_time": time.time(),
                    "elapsed_sec": round(now - t_start, 2),
                    "lr": lr,
                    "loss": round(last_loss, 6),
                    "wdl_loss": round(last_wdl, 6),
                    "spread_loss": round(last_sp, 6),
                    "brier": round(brier, 6),
                    "spread_mae_pts": round(sp_mae, 3),
                    "grad_norm_total": round(grad_norm_total, 4),
                    "grad_clipped": int(grad_norm_total > cfg.grad_clip),
                    "grad_norm_wdl": round(grad_norm_wdl, 5) if grad_norm_wdl is not None else None,
                    "grad_norm_spread": round(grad_norm_spread, 5) if grad_norm_spread is not None else None,
                    "steps_per_sec": round(sps, 2),
                    "samples_per_sec": round(sps * cfg.batch_size, 1),
                }
                if use_aux and aux_losses is not None:
                    aux_names = ("my", "opp", "my_win", "opp_win")
                    for h_i, aname in enumerate(aux_names):
                        rec[f"aux_loss_{aname}"] = round(float(aux_losses[h_i].detach().item()), 6)
                        rec[f"aux_w_{aname}"] = round(float(aux_weights[h_i]), 4)
                        rec[f"aux_ratio_{aname}"] = round(float(aux_ratios[h_i]), 4)
                if use_opp_aux and opp_reply_loss is not None:
                    rec["aux_loss_opp_reply_score"] = round(float(opp_reply_loss.detach().item()), 6)
                    rec["aux_w_opp_reply_score"] = round(float(opp_reply_weight), 4)
                    rec["aux_ratio_opp_reply_score"] = round(float(opp_reply_ratio), 4)

            # Periodic validation eval on VAL_SEED
            do_eval = (cfg.eval_val_pairs > 0) and (
                (step % eval_every == 0) or (step == total_steps)
            )
            if do_eval:
                if ema is not None and eval_model is not None:
                    ema.apply_to(eval_model)
                    active_eval_model = eval_model
                else:
                    model.eval()
                    active_eval_model = model
                eval_pol = NeuralQPolicy(
                    model=active_eval_model,
                    device=device,
                    use_bf16=use_bf16,
                    rank_mode=cfg.rank_mode,
                    hybrid_bag_threshold=cfg.hybrid_bag_threshold,
                    tta_transpose=cfg.tta_transpose_eval,
                    seed=cfg.seed + step,
                )
                res_h = evaluate_python_policy_paired_csr(
                    ctx,
                    eval_pol,
                    opponent_policy=Policy.HASTY,
                    num_pairs=cfg.eval_val_pairs,
                    master_seed=VAL_SEED,
                    batch_size=cfg.eval_batch_size,
                    num_threads=cfg.eval_num_threads,
                    include_diagnostics=False,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                res_g = evaluate_python_policy_paired_csr(
                    ctx,
                    eval_pol,
                    opponent_policy=Policy.GREEDY,
                    num_pairs=cfg.eval_val_pairs,
                    master_seed=VAL_SEED,
                    batch_size=cfg.eval_batch_size,
                    num_threads=cfg.eval_num_threads,
                    include_diagnostics=False,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                if rec is None:
                    rec = {
                        "step": step,
                        "wall_time": time.time(),
                        "elapsed_sec": round(time.perf_counter() - t_start, 2),
                        "lr": lr,
                        "loss": round(last_loss, 6),
                        "wdl_loss": round(last_wdl, 6),
                        "spread_loss": round(last_sp, 6),
                    }
                rec["val_wr_vs_hasty"] = round(res_h.win_rate, 6)
                rec["val_spread_vs_hasty"] = round(res_h.mean_spread, 3)
                rec["val_wr_vs_greedy"] = round(res_g.win_rate, 6)
                rec["val_spread_vs_greedy"] = round(res_g.mean_spread, 3)
                rec["games_per_sec"] = round(res_h.games_per_sec, 1)
                if res_h.behavior is not None:
                    rec["val_exch_rate"] = round(res_h.behavior.exchange_rate, 6)
                    rec["val_bingo_rate"] = round(res_h.behavior.bingo_rate, 6)
                    rec["val_avg_tiles"] = round(res_h.behavior.avg_tiles_played, 4)

                beh_str = ""
                if res_h.behavior is not None:
                    beh_str = (
                        f" | exch={res_h.behavior.exchange_rate * 100:.2f}% "
                        f"bingo={res_h.behavior.bingo_rate * 100:.2f}%"
                    )
                print(
                    f"[val step {step}/{total_steps}] "
                    f"vs Hasty: {res_h.win_rate * 100:.2f}% ({res_h.mean_spread:+.1f} pts) | "
                    f"vs Greedy: {res_g.win_rate * 100:.2f}% ({res_g.mean_spread:+.1f} pts)"
                    f"{beh_str} ({res_h.games_per_sec:.0f} g/s)",
                    flush=True,
                )
                if res_h.win_rate > best_val_wr:
                    best_val_wr = res_h.win_rate
                    sd_save = ema.state_dict_for_model(model) if ema is not None else None
                    _save_checkpoint(best_ckpt, model, cfg, step, metrics=rec, state_dict=sd_save)
                # Reset throughput window after eval pause
                t_win = time.perf_counter()
                steps_in_win = 0

            if rec is not None:
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                if wb_run is not None:
                    wb_log = {k: v for k, v in rec.items() if v is not None and k != "wall_time"}
                    wb_run.log(wb_log, step=step)
                if step == 1 or step % (cfg.log_every * 5) == 0 or step == total_steps:
                    print(
                        f"[step {step:5d}/{total_steps}] loss={last_loss:.4f} "
                        f"(wdl={last_wdl:.4f} sp={last_sp:.4f}) "
                        f"g_tot={grad_norm_total:.2f} "
                        f"g_w={rec.get('grad_norm_wdl', 0):.3f} g_s={rec.get('grad_norm_spread', 0):.3f} "
                        f"lr={lr:.2e} sps={rec.get('steps_per_sec', 0):.1f}",
                        flush=True,
                    )

            if step in milestone_map:
                tag = milestone_map[step]
                p = ckpt_dir / f"ckpt_{tag}.pt"
                sd_save = ema.state_dict_for_model(model) if ema is not None else None
                _save_checkpoint(p, model, cfg, step, metrics=rec, state_dict=sd_save)
                milestone_ckpts[tag] = p
                if tag == "final" and best_val_wr < 0.0:
                    _save_checkpoint(best_ckpt, model, cfg, step, metrics=rec, state_dict=sd_save)

    finally:
        metrics_f.close()
        if wb_run is not None:
            wb_run.finish()
        if own_ctx:
            ctx.close()

    elapsed = time.perf_counter() - t_start
    return TrainResult(
        run_id=cfg.run_id,
        run_dir=run_dir,
        ckpt_dir=ckpt_dir,
        final_ckpt=final_ckpt,
        best_ckpt=best_ckpt,
        milestone_ckpts=milestone_ckpts,
        total_steps=total_steps,
        elapsed_sec=elapsed,
        best_val_wr_hasty=best_val_wr,
        last_loss=last_loss,
        last_wdl_loss=last_wdl,
        last_spread_loss=last_sp,
    )
