"""Pure-MuJoCo Web-Optimized HD Video Renderer (zero PyTorch/TensorFlow imports).

Replays all recorded multi-cargo & multi-wind trajectories from `demo_rollouts.pkl`,
including animated 3D wind streamlines and cargo-colored containers, writing
zero-lag H.264 Main yuv420p +faststart MP4 files directly ready for the browser.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np

from chancay_robogym.env import ChancaySTSEnv
from chancay_robogym.render_utils import build_side_by_side_video, draw_hud, write_web_mp4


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
    """Replay saved qpos/mocap/streamlines states into MuJoCo and write web-optimized MP4."""
    env.reset(seed=777, options=traj["options"])
    frames: List[np.ndarray] = []
    sway_hist: List[float] = []

    for step_state in traj["steps"]:
        env.data.qpos[:] = step_state["qpos"]
        env.data.mocap_pos[:] = step_state["mocap_pos"]
        env.data.mocap_quat[:] = step_state["mocap_quat"]
        env._wind_force = np.asarray(step_state["wind_force"], dtype=np.float64)
        env._wind_regime = step_state.get("wind_regime", env._wind_regime)
        if "stream_pos" in step_state:
            env._stream_pos = np.asarray(step_state["stream_pos"], dtype=np.float64)
        env._update_wind_visuals()
        # Preserve exact recorded mocap positions (including AGV & streamlines)
        env.data.mocap_pos[:] = step_state["mocap_pos"]
        env.data.mocap_quat[:] = step_state["mocap_quat"]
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
                    accent_color=(22, 163, 74),
                    sway_history=sway_hist,
                    pip_frame=None,
                )
            )

    write_web_mp4(frames, output_path, fps=fps)
    print(f"   [OK] Rendered {output_path.name} ({len(frames)} frames)", flush=True)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Render web-optimized HD multi-scenario videos")
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    args = parser.parse_args()

    out = Path(args.out)
    rollout_file = out / "demo_rollouts.pkl"
    with rollout_file.open("rb") as f:
        rollouts = pickle.load(f)

    print("=== Rendering Web-Optimized HD Megapuerto de Chancay Multi-Scenario Videos ===", flush=True)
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
        agent_label="PID CLASICO (SIN ANTI-SWAY)",
        accent_color=(217, 119, 6),
        include_spreader_pip=True,
        include_departure=False,
    )

    ppo_frames = render_trajectory(
        env,
        rollouts["ppo"],
        out / "web_trained_hero_chancay.mp4",
        camera_name="hero_port",
        agent_label="PHYSICAL AI RL (PPO)",
        accent_color=(22, 163, 74),
        include_spreader_pip=True,
        include_departure=True,
    )

    render_trajectory(
        env,
        rollouts["ppo"],
        out / "web_trained_side_profile.mp4",
        camera_name="side_profile",
        agent_label="PHYSICAL AI RL (PPO) - PERFIL",
        accent_color=(37, 99, 235),
        include_spreader_pip=False,
        include_departure=True,
    )

    build_side_by_side_video(naive_frames, ppo_frames, out / "web_comparison_before_after.mp4")
    print("   [OK] Rendered web_comparison_before_after.mp4 (Before vs After 1920x540)", flush=True)

    # Render the 3 coach-requested cargo & wind showcase videos!
    if "case_fragile" in rollouts:
        render_trajectory(
            env,
            rollouts["case_fragile"],
            out / "web_case_fragile_continuous.mp4",
            camera_name="hero_port",
            agent_label="PPO | VIDRIO FRAGIL + VIENTO CONTINUO",
            accent_color=(59, 130, 246),
            include_spreader_pip=True,
            include_departure=True,
        )
    if "case_liquid" in rollouts:
        render_trajectory(
            env,
            rollouts["case_liquid"],
            out / "web_case_liquid_variable.mp4",
            camera_name="hero_port",
            agent_label="PPO | LIQUIDO ISO-TANK + VIENTO VARIABLE",
            accent_color=(14, 116, 144),
            include_spreader_pip=True,
            include_departure=True,
        )
    if "case_empty" in rollouts:
        render_trajectory(
            env,
            rollouts["case_empty"],
            out / "web_case_empty_turbulent.mp4",
            camera_name="hero_port",
            agent_label="PPO | CONTENEDOR VACIO + TURBULENCIA",
            accent_color=(217, 119, 6),
            include_spreader_pip=True,
            include_departure=True,
        )

    env.close()


if __name__ == "__main__":
    main()
