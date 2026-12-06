"""Local verification & 3D visual inspection script for ChancayPort-RoboGym.

Validates:
1. MuJoCo XML compilation & Gymnasium API compliance (check_env)
2. Zero-sag winch gravity compensation when commanding zero velocity
3. Authentic pendulum sway physics when trolley accelerates and stops abruptly
4. Multi-camera HD 3D snapshots + Naive PID baseline rollout preview
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from gymnasium.utils.env_checker import check_env
from PIL import Image

from chancay_robogym.env import ChancaySTSEnv, NaiveCraneController
from chancay_robogym.render_utils import draw_hud, record_rollout_video


def main() -> None:
    preview_dir = ROOT / "outputs" / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    print("1) Checking Gymnasium API compliance...")
    env = ChancaySTSEnv(render_mode="rgb_array", wind_strength=1.0)
    check_env(env, warn=True, skip_render_check=True)
    print("   [OK] Gymnasium check_env passed!")

    print("2) Checking zero-sag electromagnetic hoist winch brake...")
    env_calm = ChancaySTSEnv(render_mode=None, wind_strength=0.0, domain_randomization=False)
    obs, info0 = env_calm.reset(seed=0)
    hoist_start = info0["hoist_z"]
    for _ in range(40):  # 2.0 seconds of zero action
        obs, _, _, _, info_now = env_calm.step(np.zeros(3, dtype=np.float32))
    sag = abs(info_now["hoist_z"] - hoist_start)
    print(f"   Hoist start={hoist_start:.3f}m, after 2.0s zero cmd={info_now['hoist_z']:.3f}m (sag={sag:.4f}m)")
    assert sag < 0.08, f"Unexpected hoist sag: {sag}"
    print("   [OK] Winch brake holds container rock-steady!")

    print("3) Verifying physical pendulum sway dynamics...")
    env_calm.reset(seed=0)
    max_sway = 0.0
    for t in range(45):
        # Accelerate trolley rapidly for 1.0s then brake abruptly -> real pendulum sway!
        cmd = np.array([0.0, 1.0, -0.5], dtype=np.float32) if t < 20 else np.zeros(3, dtype=np.float32)
        _, _, _, _, info_s = env_calm.step(cmd)
        max_sway = max(max_sway, info_s["sway_deg"])
    print(f"   Peak induced pendulum sway after hard trolley brake: {max_sway:.2f} deg")
    assert max_sway > 4.0, f"Pendulum sway too weak ({max_sway:.2f} deg)!"
    print("   [OK] Realistic underactuated pendulum swing confirmed!")
    env_calm.close()

    print("4) Rendering 5 multi-angle 3D snapshots of Megapuerto de Chancay...")
    env_vis = ChancaySTSEnv(
        render_mode="rgb_array",
        render_width=1280,
        render_height=720,
        wind_strength=1.0,
        domain_randomization=False,
    )
    obs, info = env_vis.reset(
        seed=42,
        options={"init_gantry_x": -1.5, "init_trolley_y": -9.5, "init_hoist_z": 10.5, "target_x": 2.0, "target_y": 10.5},
    )
    # Step a few times to lift slightly into clear view
    for _ in range(18):
        obs, _, _, _, info = env_vis.step(np.array([0.15, 0.35, -0.6], dtype=np.float32))

    for cam in ("hero_port", "side_profile", "agv_landing", "aerial_twin", "spreader_cam"):
        rgb = env_vis.render(camera_name=cam)
        if cam == "hero_port":
            pip = env_vis.render(camera_name="spreader_cam")
            rgb_hud = draw_hud(rgb, info, agent_label="CHANCAYPORT DIGITAL TWIN", pip_frame=pip)
            Image.fromarray(rgb_hud).save(preview_dir / "preview_hero_hud.png")
        Image.fromarray(rgb).save(preview_dir / f"preview_{cam}.png")
        print(f"   Saved {preview_dir / f'preview_{cam}.png'}")

    print("5) Recording Naive PID baseline video to verify physics & obstacle/sway challenge...")
    naive = NaiveCraneController()
    naive.reset()
    _, summary = record_rollout_video(
        env_vis,
        lambda o: naive.predict(o)[0],
        preview_dir / "preview_naive_baseline.mp4",
        seed=777,
        options={"init_gantry_x": -2.6, "init_trolley_y": -9.5, "init_hoist_z": 12.2, "target_x": 2.4, "target_y": 10.5, "mass_tons": 20.0},
        camera_name="hero_port",
        agent_label="NAIVE PID (BEFORE RL)",
        accent_color=(245, 158, 11),
        include_spreader_pip=True,
        include_departure=False,
    )
    print(f"   Baseline summary: {summary}")
    env_vis.close()
    env.close()
    print("=== ALL LOCAL VERIFICATIONS PASSED! ===")


if __name__ == "__main__":
    main()
