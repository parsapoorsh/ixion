"""Minimal-perturbation adversarial attack on the four-view rotation scorer.

Finds a small additive change to a 224x224 eval crop so the model ranks a
chosen target rotation highest, at or above a requested softmax confidence.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.transforms import functional as TF

import constants
from checkpoint import load_checkpoint_model
from data import build_eval_transform
from inference import predict_rotations, stack_rotation_views
from utils.image_io import open_rgb

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------


def _mean_std_tensors(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(3, 1, 1)
    return mean_t, std_t


def _normalize(
    x01: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    return (x01 - mean) / std


def four_view_logits(
    x01: torch.Tensor,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Score four tensor rotations; returns shape (4,) logits (P upright each)."""
    base = _normalize(x01, mean, std)
    batch = stack_rotation_views(base, x01.device)
    return model(batch)


def _vote_from_logits(logits: torch.Tensor) -> tuple[dict[int, float], int, float]:
    probs = logits.float().softmax(dim=0).detach().cpu().numpy()
    order = np.argsort(probs)
    top1_i = int(order[-1])
    top2_i = int(order[-2])
    return (
        {deg: float(p) for deg, p in zip(constants.ROTATIONS, probs, strict=True)},
        int(constants.ROTATIONS[top1_i]),
        float(probs[top1_i] - probs[top2_i]),
    )


def _success(
    probs: dict[int, float],
    best_deg: int,
    target_deg: int,
    conf: float,
) -> bool:
    return best_deg == target_deg and probs[target_deg] >= conf


def _project_l2(delta: torch.Tensor, eps: float) -> torch.Tensor:
    flat = delta.reshape(-1)
    norm = flat.norm()
    if float(norm) > eps > 0:
        delta = delta * (eps / norm)
    return delta


def pgd_l2(
    x0: torch.Tensor,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_idx: int,
    conf: float,
    eps: float,
    steps: int,
    step_size: float,
) -> tuple[bool, torch.Tensor, dict[int, float], int]:
    """L2-bounded PGD that pushes the target rotation above ``conf``."""
    if eps <= 0:
        with torch.no_grad():
            logits = four_view_logits(x0, model, mean, std)
            probs, best_deg, _ = _vote_from_logits(logits)
        return _success(probs, best_deg, constants.ROTATIONS[target_idx], conf), torch.zeros_like(x0), probs, best_deg

    # Start with a tiny random step so the first gradient is not stuck at 0.
    delta = torch.randn_like(x0)
    delta = _project_l2(delta, min(eps, 1e-3))
    delta = (x0 + delta).clamp(0.0, 1.0) - x0

    best_delta = delta.detach().clone()
    best_probs: dict[int, float] = {}
    best_deg = -1
    hit = False

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        x_adv = (x0 + delta).clamp(0.0, 1.0)
        logits = four_view_logits(x_adv, model, mean, std)
        # Softmax cross-entropy toward the target view (maximize its mass).
        loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_idx], device=logits.device))
        # Extra push once near the confidence floor.
        p_t = logits.float().softmax(dim=0)[target_idx]
        loss = loss + F.relu(conf - p_t)

        grad = torch.autograd.grad(loss, delta)[0]
        grad_flat = grad.reshape(-1)
        grad_norm = grad_flat.norm().clamp(min=1e-12)
        with torch.no_grad():
            delta = delta - step_size * (grad / grad_norm)
            delta = _project_l2(delta, eps)
            delta = (x0 + delta).clamp(0.0, 1.0) - x0

            logits_eval = four_view_logits(x0 + delta, model, mean, std)
            probs, best_deg, _ = _vote_from_logits(logits_eval)
            if _success(probs, best_deg, constants.ROTATIONS[target_idx], conf):
                hit = True
                best_delta = delta.detach().clone()
                best_probs = probs
                break
            best_delta = delta.detach().clone()
            best_probs = probs

    return hit, best_delta, best_probs, best_deg


def refine_l2(
    x0: torch.Tensor,
    delta: torch.Tensor,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_idx: int,
    conf: float,
    steps: int,
    lr: float,
) -> torch.Tensor:
    """Shrink a successful perturbation while keeping the confidence constraint."""
    target_deg = constants.ROTATIONS[target_idx]
    work = delta.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([work], lr=lr)
    best = delta.detach().clone()
    best_norm = float(best.reshape(-1).norm())

    for _ in range(steps):
        opt.zero_grad()
        x_adv = (x0 + work).clamp(0.0, 1.0)
        # Keep delta consistent with the clamped image.
        effective = x_adv - x0
        logits = four_view_logits(x_adv, model, mean, std)
        probs_t = logits.float().softmax(dim=0)
        p_t = probs_t[target_idx]
        # Hinge on confidence + light CE so argmax stays on target.
        loss = (
            effective.reshape(-1).pow(2).sum()
            + 5.0 * F.relu(conf + 0.02 - p_t)
            + 0.5 * F.cross_entropy(
                logits.unsqueeze(0),
                torch.tensor([target_idx], device=logits.device),
            )
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            work.clamp_(-1.0, 1.0)
            x_clamp = (x0 + work).clamp(0.0, 1.0)
            work.copy_(x_clamp - x0)
            logits_eval = four_view_logits(x_clamp, model, mean, std)
            probs, best_deg, _ = _vote_from_logits(logits_eval)
            if _success(probs, best_deg, target_deg, conf):
                n = float(work.reshape(-1).norm())
                if n < best_norm:
                    best_norm = n
                    best = work.detach().clone()

    return best


def minimal_l2_attack(
    x0: torch.Tensor,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_deg: int,
    conf: float,
    max_eps: float = 8.0,
    pgd_steps: int = 60,
    refine_steps: int = 200,
    bin_iters: int = 14,
) -> tuple[bool, torch.Tensor, dict[int, float], int, float]:
    """Binary-search the smallest L2 radius that reaches the target vote."""
    target_idx = constants.ROTATIONS.index(target_deg)
    # Pixel L2 on a 3*224*224 tensor: eps is absolute L2, not per-pixel.
    lo = 0.0
    hi = max_eps
    best_delta: torch.Tensor | None = None
    best_probs: dict[int, float] = {}
    best_deg = -1

    # Quick feasibility at max_eps.
    step = max(max_eps / 20.0, 1e-3)
    ok, delta, probs, deg = pgd_l2(
        x0,
        model,
        mean,
        std,
        target_idx,
        conf,
        eps=max_eps,
        steps=pgd_steps,
        step_size=step,
    )
    if not ok:
        return False, delta, probs, deg, float(delta.reshape(-1).norm())

    best_delta = delta
    best_probs = probs
    best_deg = deg
    hi = float(delta.reshape(-1).norm())

    for _ in range(bin_iters):
        mid = 0.5 * (lo + hi)
        step = max(mid / 20.0, 1e-3)
        ok, delta, probs, deg = pgd_l2(
            x0,
            model,
            mean,
            std,
            target_idx,
            conf,
            eps=mid,
            steps=pgd_steps,
            step_size=step,
        )
        if ok:
            hi = float(delta.reshape(-1).norm())
            best_delta = delta
            best_probs = probs
            best_deg = deg
        else:
            lo = mid

    assert best_delta is not None
    refined = refine_l2(
        x0,
        best_delta,
        model,
        mean,
        std,
        target_idx,
        conf,
        steps=refine_steps,
        lr=1e-2,
    )
    with torch.no_grad():
        logits = four_view_logits((x0 + refined).clamp(0.0, 1.0), model, mean, std)
        probs, deg, _ = _vote_from_logits(logits)
        if _success(probs, deg, target_deg, conf):
            best_delta = refined
            best_probs = probs
            best_deg = deg

    l2 = float(best_delta.reshape(-1).norm())
    linf = float(best_delta.abs().max())
    logger.info(
        "attack ok target=%d conf=%.3f best_deg=%d p=%.4f L2=%.4f Linf=%.4f mean|d|=%.5f",
        target_deg,
        conf,
        best_deg,
        best_probs[target_deg],
        l2,
        linf,
        float(best_delta.abs().mean()),
    )
    return True, best_delta, best_probs, best_deg, l2


def tensor01_to_pil(x01: torch.Tensor) -> Image.Image:
    arr = (
        x01.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    return Image.fromarray(arr, mode="RGB")


def quantize01(x01: torch.Tensor) -> torch.Tensor:
    """Simulate 8-bit PNG round-trip on a [0, 1] tensor."""
    return x01.clamp(0.0, 1.0).mul(255.0).round().div(255.0)


def eval_resized(img: Image.Image) -> Image.Image:
    """Match ``T.Resize(RESIZE_SIZE)`` used by the eval transform."""
    return TF.resize(img, constants.RESIZE_SIZE)


def center_crop_box(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    left = (width - size) // 2
    top = (height - size) // 2
    return left, top, left + size, top + size


def paste_adv_into_resized(
    resized: Image.Image,
    x_adv01: torch.Tensor,
) -> Image.Image:
    """Drop the adversarial 224 crop back into the resized canvas center.

    Saving at the eval resize size makes a later ``Resize(232) + CenterCrop(224)``
    recover the same pixels (short side already 232), so the attack survives
    normal ``predict_rotations`` / browse inference.
    """
    out = resized.copy()
    box = center_crop_box(out.width, out.height, constants.INPUT_SIZE)
    out.paste(tensor01_to_pil(x_adv01), box[:2])
    return out


def run_adversarial(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    target_deg = int(args.rotation)
    conf = float(args.confidence) / 100.0
    if not 0.0 < conf <= 1.0:
        raise SystemExit("--confidence must be in (0, 100]")

    _, model, mean_std = load_checkpoint_model(
        args.checkpoint,
        device,
        weights=args.weights,
    )
    mean, std = mean_std
    mean_t, std_t = _mean_std_tensors(mean, std, device)
    preprocess = build_eval_transform(mean=mean, std=std)

    img = open_rgb(args.image)
    # Same geometry as eval/infer: resize + center crop, then attack the crop.
    resized = eval_resized(img)
    crop = TF.center_crop(resized, constants.INPUT_SIZE)
    x0 = TF.to_tensor(crop).to(device)  # [0,1], 3xHxW

    with torch.no_grad():
        base_vote = predict_rotations(model, img, device, preprocess)

    logger.info(
        "source best_deg=%d margin=%.4f probs=%s",
        base_vote["best_deg"],
        base_vote["margin"],
        {k: round(v, 4) for k, v in base_vote["probs"].items()},
    )

    if base_vote["best_deg"] == target_deg:
        raise SystemExit(
            f"model already predicts rotation {target_deg}° "
            f"(p={base_vote['probs'][target_deg]:.4f}); pick a different --rotation"
        )

    # Aim slightly above the requested confidence so 8-bit quantization still clears it.
    attack_conf = min(0.999, conf + 0.03)

    ok, delta, probs, best_deg, l2 = minimal_l2_attack(
        x0,
        model,
        mean_t,
        std_t,
        target_deg=target_deg,
        conf=attack_conf,
        max_eps=float(args.max_l2),
        pgd_steps=int(args.pgd_steps),
        refine_steps=int(args.refine_steps),
        bin_iters=int(args.bin_iters),
    )

    if not ok:
        raise SystemExit(
            f"failed to reach rotation {target_deg}° at confidence {args.confidence}% "
            f"within L2<={args.max_l2}; last best_deg={best_deg} "
            f"probs={{{', '.join(f'{k}:{v:.3f}' for k, v in probs.items())}}}"
        )

    x_adv = quantize01(x0 + delta)
    delta_q = x_adv - x0
    with torch.no_grad():
        logits_q = four_view_logits(x_adv, model, mean_t, std_t)
        probs, best_deg, _ = _vote_from_logits(logits_q)

    if not _success(probs, best_deg, target_deg, conf):
        # One more refine pass under quantized evaluation pressure.
        refined = refine_l2(
            x0,
            delta_q,
            model,
            mean_t,
            std_t,
            target_idx=constants.ROTATIONS.index(target_deg),
            conf=attack_conf,
            steps=int(args.refine_steps),
            lr=5e-3,
        )
        x_adv = quantize01(x0 + refined)
        delta_q = x_adv - x0
        with torch.no_grad():
            logits_q = four_view_logits(x_adv, model, mean_t, std_t)
            probs, best_deg, _ = _vote_from_logits(logits_q)
        if not _success(probs, best_deg, target_deg, conf):
            raise SystemExit(
                f"attack collapsed after 8-bit quantize: best_deg={best_deg} "
                f"p_target={probs.get(target_deg, 0.0):.4f} (need {conf:.2f})"
            )

    l2 = float(delta_q.reshape(-1).norm())
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save resized canvas so a later eval Resize+CenterCrop recovers the crop.
    paste_adv_into_resized(resized, x_adv).save(out_path)

    if args.diff is not None:
        # 10x amplified absolute residual for visual inspection.
        amp = (delta_q.abs() * 10.0).clamp(0.0, 1.0)
        diff_path: Path = args.diff
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        tensor01_to_pil(amp).save(diff_path)
        logger.info("wrote amplified |delta|x10 -> %s", diff_path)

    with torch.no_grad():
        saved_vote = predict_rotations(model, open_rgb(out_path), device, preprocess)
    if not _success(saved_vote["probs"], saved_vote["best_deg"], target_deg, conf):
        raise SystemExit(
            f"saved image failed eval reload: best_deg={saved_vote['best_deg']} "
            f"probs={{{', '.join(f'{k}:{v:.3f}' for k, v in saved_vote['probs'].items())}}}"
        )

    n_px = float(np.prod(tuple(x0.shape)))
    logger.info(
        "wrote adversarial image -> %s  "
        "target=%d best_deg=%d p_target=%.4f  "
        "L2=%.4f L2/sqrt(N)=%.5f Linf=%.4f reload_p=%.4f",
        out_path,
        target_deg,
        saved_vote["best_deg"],
        saved_vote["probs"][target_deg],
        l2,
        l2 / (n_px**0.5),
        float(delta_q.abs().max()),
        saved_vote["probs"][target_deg],
    )
    print(
        f"ok target={target_deg} best_deg={saved_vote['best_deg']} "
        f"p={saved_vote['probs'][target_deg]:.4f} L2={l2:.4f} "
        f"Linf={float(delta_q.abs().max()):.4f} -> {out_path}"
    )
