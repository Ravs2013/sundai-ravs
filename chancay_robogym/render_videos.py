"""Pure-MuJoCo HD Video Renderer (zero PyTorch/TensorFlow imports).

Replays recorded simulation trajectories from `demo_rollouts.pkl` using MuJoCo
offscreen rendering (EGL on GPU or OSMesa on CPU) without ever loading PyTorch
or TensorFlow LLVM libraries into the same process.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imageio.v2 as imageio
import mujoco
import numpy as np

from chancay_robogym.env import ChancaySTSEnv
from chancay_robogym.render_utils import build_side_by_side_video, draw_hud


def render_trajectory(
    env: ChancaySTSEnv,
    traj: Dict[str, Any],
    output_path: Path,
    *,
    camera_name: str,
    agent_label: str,
    accent_color: Tuple[int, int, int],
    include_spreader_pip: bool,
    include_departure: bool,
    fps: int = 20,
) -> List[np.ndarray]:
    """Replay saved qpos/mocap/wind states into MuJoCo and render HUD HD MP4."""
    env.reset(seed=777, options=traj["options"])
    frames: List[np.ndarray] = []
    sway_hist: List[float] = []

    for step_state in traj["steps"]:
        env.data.qpos[:] = step_state["qpos"]
        env.data.mocap_pos[:] = step_state["mocap_pos"]
        env.data.mocap_quat[:] = step_state["mocap_quat"]
        env._wind_force = np.asarray(step_state["wind_force"], dtype=np.float64)
        env._update_wind_indicator()
        env._update_beacons(step_state["beacon_mode"])
        env._set_visual_container_state(delivered=False)
        mujoco.mj_forward(env.model, env.data)

        info = step_state["info"]
        sway_hist.append(float(info["sway_deg"]))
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

    if include_departure and traj["summary"].get("is_success", False):
        dep_info = dict(traj["summary"])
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output_path), frames, fps=fps, macro_block_size=1)
    print(f"   [OK] Rendered {output_path.name} ({len(frames)} frames)", flush=True)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Render HD videos from saved rollouts")
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args()

    out = Path(args.out)
    rollout_file = out / "demo_rollouts.pkl"
    with rollout_file.open("rb") as f:
        rollouts = pickle.load(f)

    print("=== Rendering HD Megapuerto de Chancay Videos (Clean MuJoCo Renderer) ===", flush=True)
    env = ChancaySTSEnv(
        render_mode="rgb_array",
        camera_name="hero_port",
        render_width=args.width,
        render_height=args.height,
        wind_strength=float(rollouts.get("wind_strength", 1.0)),
        domain_randomization=False,
    )

    naive_frames = render_trajectory(
        env,
        rollouts["naive"],
        out / "baseline_naive_pid.mp4",
        camera_name="hero_port",
        agent_label="NAIVE PID (NO ANTI-SWAY)",
        accent_color=(245, 158, 11),
        include_spreader_pip=True,
        include_departure=False,
    )

    ppo_frames = render_trajectory(
        env,
        rollouts["ppo"],
        out / "trained_hero_chancay.mp4",
        camera_name="hero_port",
        agent_label="PHYSICAL AI RL (PPO)",
        accent_color=(16, 220, 155),
        include_spreader_pip=True,
        include_departure=True,
    )

    render_trajectory(
        env,
        rollouts["ppo"],
        out / "trained_side_profile.mp4",
        camera_name="side_profile",
        agent_label="PHYSICAL AI RL (PPO) - SIDE",
        accent_color=(56, 189, 248),
        include_spreader_pip=False,
        include_departure=True,
    )

    build_side_by_side_video(naive_frames, ppo_frames, out / "comparison_before_after.mp4")
    print("   [OK] Rendered comparison_before_after.mp4 (Before vs After split-screen)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
