"""Executive HUD Telemetry Overlay & Split-Screen Video Generator (Zero Neon).

Adds clean industrial Smart Port Chancay telemetry (cargo manifest, cargo
integrity %, live acceleration vs limit, wind regime & compass direction,
pendulum sway sparkline, spreader optical alignment camera) onto MuJoCo renders.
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


def _deg_to_compass(deg: float) -> str:
    dirs = ("E", "NE", "N", "NO", "O", "SO", "S", "SE")
    return dirs[int(round(deg / 45.0)) % 8]


def draw_hud(
    frame: np.ndarray,
    info: Dict[str, Any],
    agent_label: str = "PHYSICAL AI (PPO)",
    accent_color: Tuple[int, int, int] = (37, 99, 235),
    sway_history: Optional[List[float]] = None,
    pip_frame: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Overlay clean corporate Megapuerto de Chancay telemetry HUD + spreader PiP."""
    img = Image.fromarray(frame).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    f_title = _load_font(max(15, int(h * 0.030)), bold=True)
    f_sub = _load_font(max(11, int(h * 0.020)), bold=False)
    f_val = _load_font(max(13, int(h * 0.025)), bold=True)
    f_small = _load_font(max(10, int(h * 0.018)), bold=False)

    # Top sleek slate banner
    banner_h = int(h * 0.12)
    draw.rectangle([0, 0, w, banner_h], fill=(12, 18, 28, 215))
    draw.rectangle([0, banner_h - 3, w, banner_h], fill=(*accent_color, 240))

    cargo_lbl = str(info.get("cargo_label", "ESTANDAR"))
    mass_t = float(info.get("container_mass_t", 20.0))
    regime = str(info.get("wind_regime", "turbulent")).upper()
    sim_t = float(info.get("sim_time_s", 0.0))

    draw.text((16, 9), "CHANCAYPORT-ROBOGYM  |  ZPMC STS AUTOMATED CRANE", fill=(241, 245, 249, 255), font=f_title)
    draw.text(
        (16, int(banner_h * 0.54)),
        f"POLICY: {agent_label}  |  CARGA: {cargo_lbl} ({mass_t:.1f} t)  |  VIENTO: {regime}  |  T: {sim_t:.1f}s",
        fill=(180, 198, 220, 255),
        font=f_sub,
    )

    # Operational Phase Pill on Top Right
    phase = str(info.get("phase", "ACTIVE"))
    if "LOCK" in phase or "DEPARTING" in phase:
        pill_bg = (22, 163, 74, 235)
    elif "COLLISION" in phase:
        pill_bg = (220, 38, 38, 235)
    elif "ALIGN" in phase:
        pill_bg = (217, 119, 6, 235)
    else:
        pill_bg = (30, 58, 95, 235)

    pill_w = max(210, int(w * 0.25))
    pill_x0 = w - pill_w - 14
    draw.rounded_rectangle([pill_x0, 12, w - 14, banner_h - 12], radius=6, fill=pill_bg)
    draw.text((pill_x0 + 12, int(banner_h * 0.30)), phase, fill=(255, 255, 255, 255), font=f_val)

    # Bottom-left Telemetry Card (expanded cleanly for Cargo Integrity + Accel + Wind Direction)
    card_w = int(w * 0.36)
    card_h = int(h * 0.30)
    cx0, cy0 = 14, h - card_h - 14
    draw.rounded_rectangle(
        [cx0, cy0, cx0 + card_w, cy0 + card_h],
        radius=8,
        fill=(12, 18, 28, 215),
        outline=(148, 163, 184, 120),
        width=1,
    )

    sway_deg = float(info.get("sway_deg", 0.0))
    err_cm = float(info.get("alignment_error_cm", 0.0))
    wind_ms = float(info.get("wind_speed_ms", 0.0))
    wind_dir = float(info.get("wind_dir_deg", 0.0))
    accel = float(info.get("cont_accel_ms2", 0.0))
    max_acc = float(info.get("max_allowed_accel_ms2", 3.4))
    integrity = float(info.get("integrity_pct", 100.0))
    lock_pct = int(round(100.0 * float(info.get("lock_progress", 0.0))))

    sway_col = (134, 239, 172, 255) if sway_deg < 3.5 else ((252, 211, 77, 255) if sway_deg < 7.5 else (252, 165, 165, 255))
    err_col = (134, 239, 172, 255) if err_cm < 78.0 else (241, 245, 249, 255)
    acc_col = (134, 239, 172, 255) if accel <= max_acc else (252, 165, 165, 255)
    int_col = (134, 239, 172, 255) if integrity >= 90.0 else ((252, 211, 77, 255) if integrity >= 70.0 else (252, 165, 165, 255))

    rows = [
        ("BALANCEO PENDULO:", f"{sway_deg:5.2f} deg", sway_col),
        ("ERROR AGV:", f"{err_cm:6.1f} cm", err_col),
        ("VIENTO COSTERO:", f"{wind_ms:4.1f} m/s ({_deg_to_compass(wind_dir)})", (147, 197, 253, 255)),
        ("ACELERACION CARGA:", f"{accel:4.2f} / {max_acc:.1f} m/s2", acc_col),
        ("INTEGRIDAD CARGA:", f"{integrity:5.1f} %", int_col),
    ]
    step_y = int((card_h - 32) / 5.4)
    row_y = cy0 + 10
    for lbl, val, col in rows:
        draw.text((cx0 + 12, row_y), lbl, fill=(148, 163, 184, 255), font=f_small)
        draw.text((cx0 + int(card_w * 0.50), row_y - 1), val, fill=col, font=f_val)
        row_y += step_y

    # Twist-Lock Progress Bar
    draw.text((cx0 + 12, row_y + 2), "TWIST-LOCK:", fill=(148, 163, 184, 255), font=f_small)
    bar_x0 = cx0 + int(card_w * 0.38)
    bar_x1 = cx0 + card_w - 12
    bar_y0 = row_y + 4
    bar_y1 = bar_y0 + 10
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=(30, 41, 59, 235))
    fill_w = int((bar_x1 - bar_x0) * (lock_pct / 100.0))
    if fill_w > 2:
        draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=4, fill=(22, 163, 74, 245))

    # Mini Sway Sparkline Card (Bottom Center)
    if sway_history and len(sway_history) >= 2:
        sp_w = int(w * 0.23)
        sp_h = int(h * 0.16)
        sx0 = cx0 + card_w + 12
        sy0 = h - sp_h - 14
        draw.rounded_rectangle(
            [sx0, sy0, sx0 + sp_w, sy0 + sp_h],
            radius=8,
            fill=(12, 18, 28, 205),
            outline=(148, 163, 184, 100),
            width=1,
        )
        draw.text((sx0 + 10, sy0 + 6), "HISTORIAL BALANCEO (0-20 deg)", fill=(148, 163, 184, 255), font=f_small)
        pts = sway_history[-90:]
        gx0, gy0 = sx0 + 10, sy0 + 24
        gw, gh = sp_w - 20, sp_h - 32
        y_safe = gy0 + gh - int(min(1.0, 3.6 / 20.0) * gh)
        draw.line([(gx0, y_safe), (gx0 + gw, y_safe)], fill=(34, 197, 94, 140), width=1)
        poly = []
        for idx, val in enumerate(pts):
            px = gx0 + int(idx / max(1, len(pts) - 1) * gw)
            py = gy0 + gh - int(min(1.0, max(0.0, val) / 20.0) * gh)
            poly.append((px, py))
        if len(poly) >= 2:
            draw.line(poly, fill=(*accent_color, 245), width=2)

    # Optional Picture-in-Picture Spreader Optical Alignment Cam (Bottom Right)
    if pip_frame is not None:
        pip_w = int(w * 0.23)
        pip_h = int(pip_w * pip_frame.shape[0] / pip_frame.shape[1])
        px0 = w - pip_w - 14
        py0 = h - pip_h - 14
        pip_img = Image.fromarray(pip_frame).resize((pip_w, pip_h), Image.Resampling.BILINEAR).convert("RGBA")
        pdraw = ImageDraw.Draw(pip_img)
        mx, my = pip_w // 2, pip_h // 2
        pdraw.line([(mx - 16, my), (mx + 16, my)], fill=(96, 165, 250, 220), width=2)
        pdraw.line([(mx, my - 16), (mx, my + 16)], fill=(96, 165, 250, 220), width=2)
        pdraw.ellipse([mx - 11, my - 11, mx + 11, my + 11], outline=(96, 165, 250, 220), width=2)
        pdraw.rectangle([0, 0, pip_w, 19], fill=(12, 18, 28, 210))
        pdraw.text((8, 3), "CAMARA OPTICA SPREADER", fill=(203, 213, 225, 255), font=f_small)
        img.paste(pip_img, (px0, py0), pip_img)
        draw.rectangle([px0 - 1, py0 - 1, px0 + pip_w + 1, py0 + pip_h + 1], outline=(148, 163, 184, 180), width=2)

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(combined)


def write_web_mp4(frames: List[np.ndarray], output_path: Path, fps: int = 20) -> Path:
    """Write hardware-decoder-friendly H.264 Main yuv420p MP4 with faststart & 1s keyframes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Ensure exact even dimensions divisible by 2
    h, w, _ = frames[0].shape
    ew, eh = (w // 2) * 2, (h // 2) * 2
    if (ew, eh) != (w, h):
        frames = [f[:eh, :ew] for f in frames]
    imageio.mimsave(
        str(output_path),
        frames,
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=[
            "-profile:v", "main",
            "-g", str(fps),
            "-movflags", "+faststart",
            "-crf", "18",
            "-preset", "fast",
        ],
    )
    return output_path


def record_rollout_video(
    env,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    output_path: str | Path,
    *,
    seed: int = 42,
    options: Optional[Dict[str, Any]] = None,
    camera_name: str = "hero_port",
    agent_label: str = "PHYSICAL AI (PPO)",
    accent_color: Tuple[int, int, int] = (37, 99, 235),
    include_spreader_pip: bool = True,
    include_departure: bool = True,
    fps: int = 20,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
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
        frames.append(
            draw_hud(
                main_rgb,
                info,
                agent_label=agent_label,
                accent_color=accent_color,
                sway_history=sway_hist,
                pip_frame=pip_rgb,
            )
        )
        if terminated or truncated:
            break

    if include_departure and info.get("is_success", False):
        dep_info = dict(info)
        dep_info["phase"] = "AGV DEPARTING - LOAD SECURED"
        for dep_rgb in env.run_post_lock_departure(n_frames=36, camera_name=camera_name):
            frames.append(
                draw_hud(
                    dep_rgb,
                    dep_info,
                    agent_label=agent_label,
                    accent_color=(22, 163, 74),
                    sway_history=sway_hist,
                    pip_frame=None,
                )
            )

    write_web_mp4(frames, Path(output_path), fps=fps)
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
    """Combine Before (left) and After Physical AI RL (right) into a crisp 1920x540 MP4."""
    max_len = max(len(left_frames), len(right_frames))
    h, w, _ = left_frames[0].shape
    # Target exact 1920 width (958 + 4 + 958) for clean hardware decoding
    half_w = 958 if w == 960 else w
    divider = np.full((h, 4, 3), (59, 130, 246), dtype=np.uint8)
    combined_frames = []
    for i in range(max_len):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        if lf.shape[1] != half_w:
            lf = np.asarray(Image.fromarray(lf).resize((half_w, h), Image.Resampling.BILINEAR))
        if rf.shape[1] != half_w or rf.shape[0] != h:
            rf = np.asarray(Image.fromarray(rf).resize((half_w, h), Image.Resampling.BILINEAR))
        combined_frames.append(np.concatenate([lf, divider, rf], axis=1))

    return write_web_mp4(combined_frames, Path(output_path), fps=fps)
