"""Cinematic HUD Telemetry Overlay & Side-by-Side Comparison Video Generator.

Adds broadcast-grade Smart Port Chancay telemetry (sway angle gauge, live wind
compass, alignment error, container mass, operational phase badge) onto MuJoCo
renders using Pillow so it works identically on Windows and headless Colab Linux.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_hud(
    frame: np.ndarray,
    info: Dict[str, Any],
    agent_label: str = "PHYSICAL AI (PPO)",
    accent_color: Tuple[int, int, int] = (14, 210, 165),
    sway_history: Optional[List[float]] = None,
    pip_frame: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Overlay crisp Megapuerto de Chancay telemetry HUD + optional spreader-cam PiP."""
    img = Image.fromarray(frame).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _load_font(max(16, int(h * 0.032)), bold=True)
    f_sub = _load_font(max(12, int(h * 0.022)), bold=False)
    f_val = _load_font(max(15, int(h * 0.028)), bold=True)
    f_small = _load_font(max(11, int(h * 0.019)), bold=False)

    # Top sleek glass banner
    banner_h = int(h * 0.115)
    draw.rectangle([0, 0, w, banner_h], fill=(8, 16, 28, 195))
    draw.rectangle([0, banner_h - 3, w, banner_h], fill=(*accent_color, 235))

    draw.text((18, 10), "CHANCAYPORT-ROBOGYM  |  ZPMC STS AUTOMATED CRANE", fill=(238, 244, 250, 255), font=f_title)
    draw.text(
        (18, int(banner_h * 0.54)),
        f"POLICY: {agent_label}   •   MASS: {info.get('container_mass_t', 18.0):.1f} t   •   TIME: {info.get('sim_time_s', 0.0):.1f}s",
        fill=(165, 195, 220, 255),
        font=f_sub,
    )

    # Operational Phase Pill on Top Right
    phase = str(info.get("phase", "ACTIVE"))
    if "LOCK" in phase:
        pill_bg = (14, 185, 96, 235)
    elif "COLLISION" in phase:
        pill_bg = (220, 42, 38, 235)
    elif "ALIGN" in phase:
        pill_bg = (230, 165, 18, 235)
    else:
        pill_bg = (18, 110, 195, 225)

    pill_w = max(210, int(w * 0.24))
    pill_x0 = w - pill_w - 16
    draw.rounded_rectangle([pill_x0, 12, w - 16, banner_h - 12], radius=8, fill=pill_bg)
    draw.text((pill_x0 + 14, int(banner_h * 0.30)), phase, fill=(255, 255, 255, 255), font=f_val)

    # Bottom-left Telemetry Card
    card_w = int(w * 0.34)
    card_h = int(h * 0.24)
    cx0, cy0 = 16, h - card_h - 16
    draw.rounded_rectangle([cx0, cy0, cx0 + card_w, cy0 + card_h], radius=10, fill=(8, 16, 28, 195), outline=(*accent_color, 180), width=2)

    sway_deg = float(info.get("sway_deg", 0.0))
    err_cm = float(info.get("alignment_error_cm", 0.0))
    wind_ms = float(info.get("wind_speed_ms", 0.0))
    lock_pct = int(round(100.0 * float(info.get("lock_progress", 0.0))))

    sway_col = (46, 230, 128, 255) if sway_deg < 3.0 else ((250, 190, 40, 255) if sway_deg < 7.0 else (255, 78, 66, 255))
    err_col = (46, 230, 128, 255) if err_cm < 48.0 else (235, 242, 250, 255)

    row_y = cy0 + 12
    step_y = int(card_h * 0.22)
    draw.text((cx0 + 14, row_y), f"PENDULUM SWAY:", fill=(160, 185, 210, 255), font=f_small)
    draw.text((cx0 + int(card_w * 0.56), row_y - 2), f"{sway_deg:5.2f} deg", fill=sway_col, font=f_val)

    draw.text((cx0 + 14, row_y + step_y), f"AGV ALIGN ERR:", fill=(160, 185, 210, 255), font=f_small)
    draw.text((cx0 + int(card_w * 0.56), row_y + step_y - 2), f"{err_cm:6.1f} cm", fill=err_col, font=f_val)

    draw.text((cx0 + 14, row_y + 2 * step_y), f"COASTAL WIND:", fill=(160, 185, 210, 255), font=f_small)
    draw.text((cx0 + int(card_w * 0.56), row_y + 2 * step_y - 2), f"{wind_ms:5.1f} m/s", fill=(72, 224, 255, 255), font=f_val)

    draw.text((cx0 + 14, row_y + 3 * step_y), f"TWIST-LOCK:", fill=(160, 185, 210, 255), font=f_small)
    bar_x0 = cx0 + int(card_w * 0.44)
    bar_x1 = cx0 + card_w - 14
    bar_y0 = row_y + 3 * step_y + 3
    bar_y1 = bar_y0 + 12
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=(38, 52, 72, 220))
    fill_w = int((bar_x1 - bar_x0) * (lock_pct / 100.0))
    if fill_w > 2:
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=4, fill=(30, 230, 120, 245))

    # Mini Sway Sparkline Card (Bottom Center)
    if sway_history and len(sway_history) >= 2:
        sp_w = int(w * 0.24)
        sp_h = int(h * 0.16)
        sx0 = cx0 + card_w + 14
        sy0 = h - sp_h - 16
        draw.rounded_rectangle([sx0, sy0, sx0 + sp_w, sy0 + sp_h], radius=10, fill=(8, 16, 28, 185), outline=(70, 110, 150, 160), width=1)
        draw.text((sx0 + 10, sy0 + 6), "SWAY HISTORY (0-18 deg)", fill=(165, 190, 215, 255), font=f_small)
        pts = sway_history[-80:]
        gx0, gy0 = sx0 + 10, sy0 + 26
        gw, gh = sp_w - 20, sp_h - 34
        # 3-degree safe threshold line
        y_safe = gy0 + gh - int(min(1.0, 3.0 / 18.0) * gh)
        draw.line([(gx0, y_safe), (gx0 + gw, y_safe)], fill=(40, 220, 120, 120), width=1)
        poly = []
        for idx, val in enumerate(pts):
            px = gx0 + int(idx / max(1, len(pts) - 1) * gw)
            py = gy0 + gh - int(min(1.0, max(0.0, val) / 18.0) * gh)
            poly.append((px, py))
        if len(poly) >= 2:
            draw.line(poly, fill=(*accent_color, 245), width=2)

    # Optional Picture-in-Picture Spreader Optical Alignment Cam (Bottom Right)
    if pip_frame is not None:
        pip_w = int(w * 0.24)
        pip_h = int(pip_w * pip_frame.shape[0] / pip_frame.shape[1])
        px0 = w - pip_w - 16
        py0 = h - pip_h - 16
        pip_img = Image.fromarray(pip_frame).resize((pip_w, pip_h), Image.Resampling.BILINEAR).convert("RGBA")
        # Draw optical crosshair on spreader camera
        pdraw = ImageDraw.Draw(pip_img)
        mx, my = pip_w // 2, pip_h // 2
        pdraw.line([(mx - 18, my), (mx + 18, my)], fill=(0, 245, 210, 210), width=2)
        pdraw.line([(mx, my - 18), (mx, my + 18)], fill=(0, 245, 210, 210), width=2)
        pdraw.ellipse([mx - 12, my - 12, mx + 12, my + 12], outline=(0, 245, 210, 210), width=2)
        pdraw.rectangle([0, 0, pip_w, 20], fill=(8, 16, 28, 190))
        pdraw.text((8, 3), "SPREADER OPTICAL CAM", fill=(100, 235, 255, 255), font=f_small)
        img.paste(pip_img, (px0, py0), pip_img)
        draw.rectangle([px0 - 2, py0 - 2, px0 + pip_w + 2, py0 + pip_h + 2], outline=(*accent_color, 210), width=2)

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(combined)


def record_rollout_video(
    env,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    output_path: str | Path,
    *,
    seed: int = 42,
    options: Optional[Dict[str, Any]] = None,
    camera_name: str = "hero_port",
    agent_label: str = "PHYSICAL AI (PPO)",
    accent_color: Tuple[int, int, int] = (14, 210, 165),
    include_spreader_pip: bool = True,
    include_departure: bool = True,
    fps: int = 20,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Run one episode, render HUD-annotated HD frames, and write MP4."""
    obs, info = env.reset(seed=seed, options=options)
    frames: List[np.ndarray] = []
    sway_hist: List[float] = [info["sway_deg"]]
    total_reward = 0.0

    for _ in range(env.max_episode_steps):
        action = policy_fn(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        sway_hist.append(info["sway_deg"])

        main_rgb = env.render(camera_name=camera_name)
        pip_rgb = env.render(camera_name="spreader_cam") if include_spreader_pip else None
        hud_frame = draw_hud(
            main_rgb,
            info,
            agent_label=agent_label,
            accent_color=accent_color,
            sway_history=sway_hist,
            pip_frame=pip_rgb,
        )
        frames.append(hud_frame)
        if terminated or truncated:
            break

    # If Twist-Lock succeeded, append celebratory spreader retract & AGV departure!
    if include_departure and info.get("is_success", False):
        dep_info = dict(info)
        dep_info["phase"] = "AGV DEPARTING - LOAD SECURED"
        for dep_rgb in env.run_post_lock_departure(n_frames=36, camera_name=camera_name):
            frames.append(
                draw_hud(
                    dep_rgb,
                    dep_info,
                    agent_label=agent_label,
                    accent_color=(20, 230, 120),
                    sway_history=sway_hist,
                    pip_frame=None,
                )
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out), frames, fps=fps, macro_block_size=1)
    summary = dict(info)
    summary["total_reward"] = round(total_reward, 2)
    summary["num_frames"] = len(frames)
    return frames, summary


def build_side_by_side_video(
    left_frames: List[np.ndarray],
    right_frames: List[np.ndarray],
    output_path: str | Path,
    fps: int = 20,
) -> Path:
    """Combine Before (left) and After Physical AI RL (right) into one split-screen MP4."""
    max_len = max(len(left_frames), len(right_frames))
    h, w, _ = left_frames[0].shape
    divider = np.full((h, 6, 3), (20, 220, 180), dtype=np.uint8)
    combined_frames = []
    for i in range(max_len):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        if rf.shape[:2] != (h, w):
            rf = np.asarray(Image.fromarray(rf).resize((w, h), Image.Resampling.BILINEAR))
        combined_frames.append(np.concatenate([lf, divider, rf], axis=1))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out), combined_frames, fps=fps, macro_block_size=1)
    return out
