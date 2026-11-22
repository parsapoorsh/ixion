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


def mean_std_tensors(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(3, 1, 1)
    return mean_t, std_t


def normalize_image(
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
    base = normalize_image(x01, mean, std)
    batch = stack_rotation_views(base, x01.device)
    return model(batch)


def vote_from_logits(logits: torch.Tensor) -> tuple[dict[int, float], int, float]:
    probs = logits.float().softmax(dim=0).detach().cpu().numpy()
    order = np.argsort(probs)
    top1_i = int(order[-1])
    top2_i = int(order[-2])
    return (
        {deg: float(p) for deg, p in zip(constants.ROTATIONS, probs, strict=True)},
        int(constants.ROTATIONS[top1_i]),
        float(probs[top1_i] - probs[top2_i]),
    )


def attack_hit(
    probs: dict[int, float],
    best_deg: int,
    target_deg: int,
    conf: float,
) -> bool:
    return best_deg == target_deg and probs[target_deg] >= conf


def project_l2(delta: torch.Tensor, eps: float) -> torch.Tensor:
    flat = delta.reshape(-1)
    norm = flat.norm()
    if float(norm) > eps > 0:
        delta = delta * (eps / norm)
    return delta


def quantize01(x01: torch.Tensor) -> torch.Tensor:
    """Simulate 8-bit PNG round-trip on a [0, 1] tensor."""
    return x01.clamp(0.0, 1.0).mul(255.0).round().div(255.0)


def quantize01_ste(x01: torch.Tensor) -> torch.Tensor:
    """8-bit quantize with straight-through gradient for the continuous input."""
    q = quantize01(x01)
    return x01 + (q - x01).detach()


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
    """L2-bounded PGD that pushes the target rotation above ``conf`` after 8-bit quantize."""
    target_deg = constants.ROTATIONS[target_idx]
    if eps <= 0:
        with torch.no_grad():
            logits = four_view_logits(quantize01(x0), model, mean, std)
            probs, best_deg, _ = vote_from_logits(logits)
        return attack_hit(probs, best_deg, target_deg, conf), torch.zeros_like(x0), probs, best_deg

    # Start with a tiny random step so the first gradient is not stuck at 0.
    delta = torch.randn_like(x0)
    delta = project_l2(delta, min(eps, 1e-3))
    delta = (x0 + delta).clamp(0.0, 1.0) - x0

    best_delta = delta.detach().clone()
    best_probs: dict[int, float] = {}
    best_deg = -1
    hit = False

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        x_adv = quantize01_ste((x0 + delta).clamp(0.0, 1.0))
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
            delta = project_l2(delta, eps)
            delta = (x0 + delta).clamp(0.0, 1.0) - x0

            x_q = quantize01(x0 + delta)
            logits_eval = four_view_logits(x_q, model, mean, std)
            probs, best_deg, _ = vote_from_logits(logits_eval)
            # Store the post-quantize residual so saved PNGs match what we scored.
            scored_delta = x_q - x0
            if attack_hit(probs, best_deg, target_deg, conf):
                hit = True
                best_delta = scored_delta.detach().clone()
                best_probs = probs
                break
            best_delta = scored_delta.detach().clone()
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
    """Shrink a successful perturbation while keeping the quantized confidence constraint."""
    target_deg = constants.ROTATIONS[target_idx]
    work = delta.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([work], lr=lr)
    best = delta.detach().clone()
    best_norm = float(best.reshape(-1).norm())

    for _ in range(steps):
        opt.zero_grad()
        x_adv = quantize01_ste((x0 + work).clamp(0.0, 1.0))
        effective = x_adv - x0
        logits = four_view_logits(x_adv, model, mean, std)
        p_t = logits.float().softmax(dim=0)[target_idx]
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
            x_q = quantize01((x0 + work).clamp(0.0, 1.0))
            work.copy_(x_q - x0)
            logits_eval = four_view_logits(x_q, model, mean, std)
            probs, best_deg, _ = vote_from_logits(logits_eval)
            if attack_hit(probs, best_deg, target_deg, conf):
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
    """Binary-search the smallest L2 radius that reaches the target vote after quantize."""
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
    hi = max(float(delta.reshape(-1).norm()), 1e-6)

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
            hi = max(float(delta.reshape(-1).norm()), 1e-6)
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
        x_q = quantize01((x0 + refined).clamp(0.0, 1.0))
        logits = four_view_logits(x_q, model, mean, std)
        probs, deg, _ = vote_from_logits(logits)
        if attack_hit(probs, deg, target_deg, conf):
            best_delta = x_q - x0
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


def eval_resized(img: Image.Image) -> Image.Image:
    """Match ``T.Resize(RESIZE_SIZE)`` used by the eval transform."""
    return TF.resize(img, constants.RESIZE_SIZE)


def center_crop_box(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    left = (width - size) // 2
    top = (height - size) // 2
    return left, top, left + size, top + size


def crop_box_in_original(
    orig_size: tuple[int, int],
    resized_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map the eval center-crop rectangle from resized space back to original pixels.

    ``orig_size`` / ``resized_size`` are PIL ``(width, height)``.
    Returns ``(left, top, right, bottom)`` in original coordinates.
    """
    ow, oh = orig_size
    rw, rh = resized_size
    left, top, right, bottom = center_crop_box(rw, rh, constants.INPUT_SIZE)
    sx = ow / rw
    sy = oh / rh
    ol = int(round(left * sx))
    ot = int(round(top * sy))
    oright = int(round(right * sx))
    obottom = int(round(bottom * sy))
    ol = max(0, min(ol, ow - 1))
    ot = max(0, min(ot, oh - 1))
    oright = max(ol + 1, min(oright, ow))
    obottom = max(ot + 1, min(obottom, oh))
    return ol, ot, oright, obottom


def upsample_delta_to_original(
    delta_224: torch.Tensor,
    orig_size: tuple[int, int],
    resized_size: tuple[int, int],
    gain: float = 1.0,
) -> torch.Tensor:
    """Resize the 224 residual into a full-resolution delta canvas (CxHxW, [gain]*pattern).

    Only the eval center-crop region is non-zero; everywhere else stays 0 so the
    rest of the original photo is unchanged.
    """
    ow, oh = orig_size
    ol, ot, oright, obottom = crop_box_in_original(orig_size, resized_size)
    bw = oright - ol
    bh = obottom - ot
    # delta_224 is CxHxW on device; build the full canvas on CPU for compositing.
    delta_up = F.interpolate(
        (delta_224.detach().float() * gain).unsqueeze(0).cpu(),
        size=(bh, bw),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    canvas = torch.zeros(3, oh, ow, dtype=torch.float32)
    canvas[:, ot:obottom, ol:oright] = delta_up
    return canvas


def apply_delta_to_original(
    img: Image.Image,
    delta_224: torch.Tensor,
    resized_size: tuple[int, int],
    gain: float = 1.0,
) -> tuple[Image.Image, torch.Tensor]:
    """Add the upsampled attack residual to the original image.

    Returns the composited RGB image (same size as ``img``) and the full-res delta.
    """
    img_t = TF.to_tensor(img)  # CxHxW in [0, 1]
    delta_full = upsample_delta_to_original(
        delta_224,
        orig_size=img.size,
        resized_size=resized_size,
        gain=gain,
    )
    out_t = (img_t + delta_full).clamp(0.0, 1.0)
    # Match 8-bit file bytes.
    out_t = quantize01(out_t)
    delta_applied = out_t - img_t
    return tensor01_to_pil(out_t), delta_applied


def project_attack_to_original(
    img: Image.Image,
    delta_224: torch.Tensor,
    resized_size: tuple[int, int],
    model: nn.Module,
    device: torch.device,
    preprocess,
    target_deg: int,
    conf: float,
    max_gain: float = 8.0,
) -> tuple[Image.Image, torch.Tensor, dict[int, float], int, float]:
    """Upsample the crop residual onto ``img`` and raise gain until eval reload hits.

    Bilinear resize on the way back into eval softens the pattern, so a gain of 1
    often undershoots; binary-search the smallest gain that still clears ``conf``.
    """
    lo = 0.0
    hi = 1.0
    best_img: Image.Image | None = None
    best_delta: torch.Tensor | None = None
    best_probs: dict[int, float] = {}
    best_deg = -1
    best_gain = 1.0

    # Grow hi until the full-size image fools eval, or max_gain is hit.
    while hi <= max_gain + 1e-9:
        cand, delta_full = apply_delta_to_original(img, delta_224, resized_size, gain=hi)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        if attack_hit(vote["probs"], vote["best_deg"], target_deg, conf):
            best_img = cand
            best_delta = delta_full
            best_probs = vote["probs"]
            best_deg = vote["best_deg"]
            best_gain = hi
            break
        lo = hi
        hi = min(hi * 1.5, max_gain) if hi < max_gain else max_gain + 1.0
        if hi > max_gain and lo >= max_gain:
            break
        if hi == lo:
            break

    if best_img is None:
        # Last attempt at max_gain for the error report.
        cand, delta_full = apply_delta_to_original(img, delta_224, resized_size, gain=max_gain)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        return cand, delta_full, vote["probs"], vote["best_deg"], max_gain

    # Binary-search the smallest working gain in [lo, best_gain].
    lo_g = lo
    hi_g = best_gain
    for _ in range(12):
        mid = 0.5 * (lo_g + hi_g)
        cand, delta_full = apply_delta_to_original(img, delta_224, resized_size, gain=mid)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        if attack_hit(vote["probs"], vote["best_deg"], target_deg, conf):
            hi_g = mid
            best_img = cand
            best_delta = delta_full
            best_probs = vote["probs"]
            best_deg = vote["best_deg"]
            best_gain = mid
        else:
            lo_g = mid

    assert best_img is not None and best_delta is not None
    return best_img, best_delta, best_probs, best_deg, best_gain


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
    mean_t, std_t = mean_std_tensors(mean, std, device)
    preprocess = build_eval_transform(mean=mean, std=std)

    img = open_rgb(args.image)
    orig_size = img.size  # (W, H)
    # Same geometry as eval/infer: resize + center crop, then attack the crop.
    resized = eval_resized(img)
    resized_size = resized.size
    crop = TF.center_crop(resized, constants.INPUT_SIZE)
    x0 = TF.to_tensor(crop).to(device)  # [0,1], 3xHxW

    with torch.no_grad():
        base_vote = predict_rotations(model, img, device, preprocess)

    logger.info(
        "source size=%sx%s best_deg=%d margin=%.4f probs=%s",
        orig_size[0],
        orig_size[1],
        base_vote["best_deg"],
        base_vote["margin"],
        {k: round(v, 4) for k, v in base_vote["probs"].items()},
    )

    if base_vote["best_deg"] == target_deg:
        raise SystemExit(
            f"model already predicts rotation {target_deg}° "
            f"(p={base_vote['probs'][target_deg]:.4f}); pick a different --rotation"
        )

    # Search scores the 8-bit image directly; small headroom covers PNG reload noise.
    attack_conf = min(0.999, conf + 0.02)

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

    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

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
        probs, best_deg, _ = vote_from_logits(logits_q)

    if not attack_hit(probs, best_deg, target_deg, conf):
        raise SystemExit(
            f"attack missed after 8-bit quantize: best_deg={best_deg} "
            f"p_target={probs.get(target_deg, 0.0):.4f} (need {conf:.2f})"
        )

    out_img, delta_full, probs, best_deg, gain = project_attack_to_original(
        img,
        delta_q,
        resized_size=resized_size,
        model=model,
        device=device,
        preprocess=preprocess,
        target_deg=target_deg,
        conf=conf,
    )
    if not attack_hit(probs, best_deg, target_deg, conf):
        raise SystemExit(
            f"full-size projection failed: best_deg={best_deg} "
            f"p_target={probs.get(target_deg, 0.0):.4f} (need {conf:.2f}); "
            f"try a lower --confidence or higher --max-l2"
        )

    if out_img.size != orig_size:
        raise RuntimeError(f"output size {out_img.size} != input size {orig_size}")

    out_img.save(out_path)

    if args.diff is not None:
        # 10x amplified absolute residual over the full original canvas.
        amp = (delta_full.abs() * 10.0).clamp(0.0, 1.0)
        diff_path: Path = args.diff
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        tensor01_to_pil(amp).save(diff_path)
        logger.info("wrote amplified |delta|x10 -> %s", diff_path)

    with torch.no_grad():
        saved_vote = predict_rotations(model, open_rgb(out_path), device, preprocess)
    if not attack_hit(saved_vote["probs"], saved_vote["best_deg"], target_deg, conf):
        raise SystemExit(
            f"saved image failed eval reload: best_deg={saved_vote['best_deg']} "
            f"probs={{{', '.join(f'{k}:{v:.3f}' for k, v in saved_vote['probs'].items())}}}"
        )

    l2_full = float(delta_full.reshape(-1).norm())
    linf_full = float(delta_full.abs().max())
    logger.info(
        "wrote adversarial image -> %s  size=%sx%s  "
        "target=%d best_deg=%d p_target=%.4f  "
        "crop_L2=%.4f full_L2=%.4f Linf=%.4f gain=%.3f",
        out_path,
        orig_size[0],
        orig_size[1],
        target_deg,
        saved_vote["best_deg"],
        saved_vote["probs"][target_deg],
        float(delta_q.reshape(-1).norm()),
        l2_full,
        linf_full,
        gain,
    )
    print(
        f"ok target={target_deg} best_deg={saved_vote['best_deg']} "
        f"p={saved_vote['probs'][target_deg]:.4f} "
        f"size={orig_size[0]}x{orig_size[1]} "
        f"L2={l2_full:.4f} Linf={linf_full:.4f} gain={gain:.3f} -> {out_path}"
    )
