"""Minimal-perturbation adversarial attack on the four-view rotation scorer.

Finds a small additive change to a 224x224 eval crop so the model ranks a
chosen target rotation highest, at or above a requested softmax confidence.
The residual is then upsampled onto the original-resolution image.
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
from gradcam import GradCAM
from inference import circular_mean_angle, predict_rotations, stack_rotation_views
from rendering import render_rotation_grid
from utils.image_io import open_rgb

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------


def four_view_logits(
    x01: torch.Tensor,
    model: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Score four tensor rotations; returns shape (4,) logits (P upright each)."""
    batch = stack_rotation_views((x01 - mean) / std, x01.device)
    return model(batch)


def vote_from_logits(logits: torch.Tensor) -> tuple[dict[int, float], int]:
    probs = logits.float().softmax(dim=0).detach().cpu().numpy()
    top1_i = int(np.argmax(probs))
    return (
        {deg: float(p) for deg, p in zip(constants.ROTATIONS, probs, strict=True)},
        int(constants.ROTATIONS[top1_i]),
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
            probs, best_deg = vote_from_logits(logits)
        return attack_hit(probs, best_deg, target_deg, conf), torch.zeros_like(x0), probs, best_deg

    # Start with a tiny random step so the first gradient is not stuck at 0.
    delta = torch.randn_like(x0)
    delta = project_l2(delta, min(eps, 1e-3))
    delta = (x0 + delta).clamp(0.0, 1.0) - x0

    best_delta = delta.detach().clone()
    best_probs: dict[int, float] = {}
    best_deg = -1
    hit = False

    for step_i in range(steps):
        delta = delta.detach().requires_grad_(True)
        x_adv = quantize01_ste((x0 + delta).clamp(0.0, 1.0))
        logits = four_view_logits(x_adv, model, mean, std)
        # Softmax cross-entropy toward the target view (maximize its mass).
        loss = F.cross_entropy(
            logits.unsqueeze(0),
            torch.tensor([target_idx], device=logits.device),
        )
        p_t = logits.float().softmax(dim=0)[target_idx]
        loss = loss + F.relu(conf - p_t)

        grad = torch.autograd.grad(loss, delta)[0]
        grad_norm = grad.reshape(-1).norm().clamp(min=1e-12)
        with torch.no_grad():
            delta = delta - step_size * (grad / grad_norm)
            delta = project_l2(delta, eps)
            delta = (x0 + delta).clamp(0.0, 1.0) - x0

            x_q = quantize01(x0 + delta)
            logits_eval = four_view_logits(x_q, model, mean, std)
            probs, best_deg = vote_from_logits(logits_eval)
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


def apply_delta_to_original(
    img: Image.Image,
    delta_224: torch.Tensor,
    resized_size: tuple[int, int],
    gain: float = 1.0,
) -> tuple[Image.Image, torch.Tensor]:
    """Add the upsampled 224-crop residual onto the original image.

    Only the eval center-crop region is changed; the rest of the photo is
    untouched. Returns the composited RGB image (same size as ``img``) and
    the full-res delta that was applied after 8-bit quantize.
    """
    ow, oh = img.size
    rw, rh = resized_size
    left = (rw - constants.INPUT_SIZE) // 2
    top = (rh - constants.INPUT_SIZE) // 2
    right = left + constants.INPUT_SIZE
    bottom = top + constants.INPUT_SIZE
    sx = ow / rw
    sy = oh / rh
    ol = max(0, min(int(round(left * sx)), ow - 1))
    ot = max(0, min(int(round(top * sy)), oh - 1))
    oright = max(ol + 1, min(int(round(right * sx)), ow))
    obottom = max(ot + 1, min(int(round(bottom * sy)), oh))

    delta_up = F.interpolate(
        (delta_224.detach().float() * gain).unsqueeze(0).cpu(),
        size=(obottom - ot, oright - ol),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    delta_full = torch.zeros(3, oh, ow, dtype=torch.float32)
    delta_full[:, ot:obottom, ol:oright] = delta_up

    img_t = TF.to_tensor(img)
    out_t = quantize01((img_t + delta_full).clamp(0.0, 1.0))
    return tensor01_to_pil(out_t), out_t - img_t


def run_adversarial(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    target_deg = int(args.rotation)
    conf = float(args.confidence) / 100.0
    if not 0.0 < conf <= 1.0:
        raise SystemExit("--confidence must be in (0, 100]")

    payload_model = load_checkpoint_model(
        args.checkpoint,
        device,
        weights=args.weights,
    )
    model = payload_model[1]
    mean, std = payload_model[2]
    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(3, 1, 1)
    preprocess = build_eval_transform(mean=mean, std=std)

    img = open_rgb(args.image)
    orig_size = img.size  # (W, H)
    # Same geometry as eval/infer: resize + center crop, then attack the crop.
    resized = TF.resize(img, constants.RESIZE_SIZE)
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
    target_idx = constants.ROTATIONS.index(target_deg)
    max_eps = float(args.max_l2)
    pgd_steps = int(args.pgd_steps)
    refine_steps = int(args.refine_steps)
    bin_iters = int(args.bin_iters)

    # --- minimal L2 attack on the eval crop (binary-search radius + refine) ---
    step = max(max_eps / 20.0, 1e-3)
    ok, delta, probs, best_deg = pgd_l2(
        x0,
        model,
        mean_t,
        std_t,
        target_idx,
        attack_conf,
        eps=max_eps,
        steps=pgd_steps,
        step_size=step,
    )
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not ok:
        raise SystemExit(
            f"failed to reach rotation {target_deg}° at confidence {args.confidence}% "
            f"within L2<={args.max_l2}; last best_deg={best_deg} "
            f"probs={{{', '.join(f'{k}:{v:.3f}' for k, v in probs.items())}}}"
        )

    best_delta = delta
    best_probs = probs
    lo = 0.0
    hi = max(float(delta.reshape(-1).norm()), 1e-6)
    for bin_i in range(bin_iters):
        mid = 0.5 * (lo + hi)
        step = max(mid / 20.0, 1e-3)
        ok, delta, probs, deg = pgd_l2(
            x0,
            model,
            mean_t,
            std_t,
            target_idx,
            attack_conf,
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

    # Shrink residual while keeping the quantized confidence constraint.
    work = best_delta.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([work], lr=1e-2)
    refined = best_delta.detach().clone()
    best_norm = float(refined.reshape(-1).norm())
    for refine_i in range(refine_steps):
        opt.zero_grad()
        x_adv = quantize01_ste((x0 + work).clamp(0.0, 1.0))
        logits = four_view_logits(x_adv, model, mean_t, std_t)
        p_t = logits.float().softmax(dim=0)[target_idx]
        loss = (
            (x_adv - x0).reshape(-1).pow(2).sum()
            + 5.0 * F.relu(attack_conf + 0.02 - p_t)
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
            logits_eval = four_view_logits(x_q, model, mean_t, std_t)
            probs, deg = vote_from_logits(logits_eval)
            if attack_hit(probs, deg, target_deg, attack_conf):
                n = float(work.reshape(-1).norm())
                if n < best_norm:
                    best_norm = n
                    refined = work.detach().clone()

    with torch.no_grad():
        x_q = quantize01((x0 + refined).clamp(0.0, 1.0))
        logits = four_view_logits(x_q, model, mean_t, std_t)
        probs, deg = vote_from_logits(logits)
        if attack_hit(probs, deg, target_deg, attack_conf):
            best_delta = x_q - x0
            best_probs = probs
            best_deg = deg

    logger.info(
        "attack ok target=%d conf=%.3f best_deg=%d p=%.4f L2=%.4f Linf=%.4f mean|d|=%.5f",
        target_deg,
        attack_conf,
        best_deg,
        best_probs[target_deg],
        float(best_delta.reshape(-1).norm()),
        float(best_delta.abs().max()),
        float(best_delta.abs().mean()),
    )

    x_adv = quantize01(x0 + best_delta)
    delta_q = x_adv - x0
    with torch.no_grad():
        logits_q = four_view_logits(x_adv, model, mean_t, std_t)
        probs, best_deg = vote_from_logits(logits_q)

    if not attack_hit(probs, best_deg, target_deg, conf):
        raise SystemExit(
            f"attack missed after 8-bit quantize: best_deg={best_deg} "
            f"p_target={probs.get(target_deg, 0.0):.4f} (need {conf:.2f})"
        )

    # --- project crop residual onto full-resolution original; raise gain if needed ---
    max_gain = 8.0
    lo_g = 0.0
    hi_g = 1.0
    out_img: Image.Image | None = None
    delta_full: torch.Tensor | None = None
    gain = 1.0

    while hi_g <= max_gain + 1e-9:
        cand, delta_cand = apply_delta_to_original(img, delta_q, resized_size, gain=hi_g)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        if attack_hit(vote["probs"], vote["best_deg"], target_deg, conf):
            out_img = cand
            delta_full = delta_cand
            probs = vote["probs"]
            best_deg = vote["best_deg"]
            gain = hi_g
            break
        lo_g = hi_g
        if hi_g < max_gain:
            hi_g = min(hi_g * 1.5, max_gain)
        elif lo_g >= max_gain:
            break
        else:
            hi_g = max_gain + 1.0

    if out_img is None or delta_full is None:
        cand, delta_cand = apply_delta_to_original(img, delta_q, resized_size, gain=max_gain)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        raise SystemExit(
            f"full-size projection failed: best_deg={vote['best_deg']} "
            f"p_target={vote['probs'].get(target_deg, 0.0):.4f} (need {conf:.2f}); "
            f"try a lower --confidence or higher --max-l2"
        )

    # Binary-search the smallest working gain in [lo_g, gain].
    lo_bin = lo_g
    hi_bin = gain
    for gain_i in range(12):
        mid = 0.5 * (lo_bin + hi_bin)
        cand, delta_cand = apply_delta_to_original(img, delta_q, resized_size, gain=mid)
        with torch.no_grad():
            vote = predict_rotations(model, cand, device, preprocess)
        if attack_hit(vote["probs"], vote["best_deg"], target_deg, conf):
            hi_bin = mid
            out_img = cand
            delta_full = delta_cand
            probs = vote["probs"]
            best_deg = vote["best_deg"]
            gain = mid
        else:
            lo_bin = mid

    if out_img.size != orig_size:
        raise RuntimeError(f"output size {out_img.size} != input size {orig_size}")

    out_img.save(out_path)

    if args.diff is not None:
        amp = (delta_full.abs() * 10.0).clamp(0.0, 1.0)
        pixel_diff_path: Path = args.diff
        pixel_diff_path.parent.mkdir(parents=True, exist_ok=True)
        tensor01_to_pil(amp).save(pixel_diff_path)
        logger.info("wrote amplified |delta|x10 -> %s", pixel_diff_path)

    with torch.no_grad():
        saved_vote = predict_rotations(model, open_rgb(out_path), device, preprocess)
    if not attack_hit(saved_vote["probs"], saved_vote["best_deg"], target_deg, conf):
        raise SystemExit(
            f"saved image failed eval reload: best_deg={saved_vote['best_deg']} "
            f"probs={{{', '.join(f'{k}:{v:.3f}' for k, v in saved_vote['probs'].items())}}}"
        )

    # Guided GradCAM of source vs adversarial + |guided| diff grid.
    cam = GradCAM(model, device, mean, std)
    orig_displays, orig_probs, orig_cams, orig_tensors = cam.rotations(img)
    adv_displays, adv_probs, adv_cams, adv_tensors = cam.rotations(out_img)
    orig_guided = cam.guided(orig_tensors, orig_cams)
    adv_guided = cam.guided(adv_tensors, adv_cams)

    orig_angle = circular_mean_angle(orig_probs)
    adv_angle = circular_mean_angle(adv_probs)
    gc_orig = out_path.parent / f"{out_path.stem}_guidedcam_orig.png"
    gc_adv = out_path.parent / f"{out_path.stem}_guidedcam_adv.png"
    gc_diff = out_path.parent / f"{out_path.stem}_guidedcam_diff.png"

    render_rotation_grid(
        orig_displays,
        orig_probs,
        orig_guided,
        f"original guided  circular_mean={orig_angle:.1f}°",
        gc_orig,
        colormap="inferno",
    )
    render_rotation_grid(
        adv_displays,
        adv_probs,
        adv_guided,
        f"adversarial guided  circular_mean={adv_angle:.1f}°",
        gc_adv,
        colormap="inferno",
    )

    # Per-view |guided_orig - guided_adv|, normalized per cell; overlaid on adv crop.
    diff_cams: list[np.ndarray] = []
    for map_o, map_a in zip(orig_guided, adv_guided, strict=True):
        diff = np.abs(map_o.astype(np.float32) - map_a.astype(np.float32))
        peak = float(diff.max())
        if peak > 0:
            diff = diff / peak
        diff_cams.append(diff)
    render_rotation_grid(
        adv_displays,
        adv_probs,
        diff_cams,
        (
            f"|guided orig − adv|  "
            f"(adv probs; orig angle={orig_angle:.1f}° adv={adv_angle:.1f}°)"
        ),
        gc_diff,
        colormap="inferno",
    )
    logger.info(
        "guidedcam orig=%s adv=%s diff=%s  (orig_angle=%.1f adv_angle=%.1f)",
        gc_orig,
        gc_adv,
        gc_diff,
        orig_angle,
        adv_angle,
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
    print(f"guidedcam orig={gc_orig}")
    print(f"guidedcam adv={gc_adv}")
    print(f"guidedcam diff={gc_diff}")
