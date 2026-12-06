"""Vectorized PPO Training, Benchmarking & Media Generation for ChancayPort-RoboGym.

Designed to run blazingly fast both locally (for sanity checks) and on Google Colab Pro
(T4 / L4 / A100 GPU) with minimal compute-unit consumption (~1-3 units total).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from chancay_robogym.env import ChancaySTSEnv, NaiveCraneController
from chancay_robogym.render_utils import build_side_by_side_video, record_rollout_video


class ChancayMetricsCallback(BaseCallback):
    """Logs episode reward, twist-lock success rate, sway, and collision rate during PPO."""

    def __init__(self, log_path: Path, eval_interval: int = 20_000, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.log_path = log_path
        self.eval_interval = eval_interval
        self.history: List[Dict[str, float]] = []
        self._ep_rewards: List[float] = []
        self._ep_successes: List[float] = []
        self._ep_max_sways: List[float] = []
        self._ep_collisions: List[float] = []
        self._ep_times: List[float] = []
        self._last_logged_step = 0
        self._t0 = time.time()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done and "episode" in info:
                self._ep_rewards.append(float(info["episode"]["r"]))
                self._ep_successes.append(1.0 if info.get("is_success", False) else 0.0)
                self._ep_max_sways.append(float(info.get("max_sway_deg", 0.0)))
                self._ep_collisions.append(1.0 if info.get("collision", False) else 0.0)
                self._ep_times.append(float(info.get("sim_time_s", 0.0)))

        if self.num_timesteps - self._last_logged_step >= self.eval_interval and self._ep_rewards:
            self._last_logged_step = self.num_timesteps
            w = min(40, len(self._ep_rewards))
            entry = {
                "timesteps": int(self.num_timesteps),
                "elapsed_s": round(time.time() - self._t0, 1),
                "mean_reward": round(float(np.mean(self._ep_rewards[-w:])), 2),
                "success_rate_pct": round(100.0 * float(np.mean(self._ep_successes[-w:])), 1),
                "mean_max_sway_deg": round(float(np.mean(self._ep_max_sways[-w:])), 2),
                "collision_rate_pct": round(100.0 * float(np.mean(self._ep_collisions[-w:])), 1),
                "mean_cycle_s": round(float(np.mean(self._ep_times[-w:])), 2),
            }
            self.history.append(entry)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
            if self.verbose:
                print(
                    f"[Step {entry['timesteps']:>7,d} | {entry['elapsed_s']:5.1f}s] "
                    f"Reward: {entry['mean_reward']:7.1f} | "
                    f"Success: {entry['success_rate_pct']:5.1f}% | "
                    f"MaxSway: {entry['mean_max_sway_deg']:4.2f} deg | "
                    f"Collision: {entry['collision_rate_pct']:4.1f}% | "
                    f"Cycle: {entry['mean_cycle_s']:4.1f}s",
                    flush=True,
                )
        return True


def make_env_fn(seed: int, wind_strength: float = 1.0, domain_randomization: bool = True):
    def _init():
        env = ChancaySTSEnv(
            render_mode=None,
            wind_strength=wind_strength,
            domain_randomization=domain_randomization,
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def evaluate_policy_suite(
    model: Optional[PPO],
    vec_norm: Optional[VecNormalize],
    controller_type: str,
    n_episodes: int = 15,
    wind_strength: float = 1.0,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    """Evaluate a controller over identical randomized Chancay Port episodes."""
    env = ChancaySTSEnv(render_mode=None, wind_strength=wind_strength, domain_randomization=True)
    naive = NaiveCraneController()

    rewards, successes, collisions, max_sways, final_errs, cycle_times = [], [], [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=base_seed + i)
        naive.reset()
        ep_rew = 0.0
        for _ in range(env.max_episode_steps):
            if controller_type == "random":
                action = env.action_space.sample()
            elif controller_type == "naive":
                action, _ = naive.predict(obs, deterministic=True)
            else:
                assert model is not None
                norm_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
                action, _ = model.predict(norm_obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ep_rew += float(r)
            if term or trunc:
                break
        rewards.append(ep_rew)
        successes.append(1.0 if info["is_success"] else 0.0)
        collisions.append(1.0 if info["collision"] else 0.0)
        max_sways.append(float(info["max_sway_deg"]))
        final_errs.append(float(info["alignment_error_cm"]))
        cycle_times.append(float(info["sim_time_s"]))

    env.close()
    return {
        "controller": controller_type,
        "episodes": n_episodes,
        "mean_reward": round(float(np.mean(rewards)), 2),
        "success_rate_pct": round(100.0 * float(np.mean(successes)), 1),
        "collision_rate_pct": round(100.0 * float(np.mean(collisions)), 1),
        "mean_max_sway_deg": round(float(np.mean(max_sways)), 2),
        "mean_final_error_cm": round(float(np.mean(final_errs)), 1),
        "mean_cycle_time_s": round(float(np.mean(cycle_times)), 2),
    }


def plot_training_dashboard(
    history: List[Dict[str, float]],
    benchmark: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> None:
    """Create a dark-themed hackathon-grade KPI & learning curve dashboard PNG."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor="#0A1220")
    fig.suptitle(
        "CHANCAYPORT-ROBOGYM  |  Physical AI Reinforcement Learning Benchmarks (Megapuerto de Chancay)",
        fontsize=14,
        fontweight="bold",
        color="#EAF4FF",
        y=0.97,
    )

    steps = [h["timesteps"] / 1000.0 for h in history] if history else [0]
    rewards = [h["mean_reward"] for h in history] if history else [0]
    succ = [h["success_rate_pct"] for h in history] if history else [0]
    sway = [h["mean_max_sway_deg"] for h in history] if history else [0]

    # Panel 1: Episode Reward Curve
    ax = axes[0, 0]
    ax.set_facecolor("#0E1A2E")
    ax.plot(steps, rewards, color="#0EE2B2", linewidth=2.6, marker="o", markersize=4)
    ax.fill_between(steps, rewards, min(rewards) - 10, color="#0EE2B2", alpha=0.14)
    ax.set_title("PPO Mean Episode Reward", color="#DCEBFF", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)", color="#9EB8D6")
    ax.set_ylabel("Episode Return", color="#9EB8D6")
    ax.grid(alpha=0.18)

    # Panel 2: Twist-Lock Success Rate (%)
    ax = axes[0, 1]
    ax.set_facecolor("#0E1A2E")
    ax.plot(steps, succ, color="#38BDF8", linewidth=2.6, marker="s", markersize=4)
    ax.fill_between(steps, succ, 0, color="#38BDF8", alpha=0.16)
    ax.set_ylim(-2, 105)
    ax.set_title("Twist-Lock Precision Success Rate (%)", color="#DCEBFF", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)", color="#9EB8D6")
    ax.set_ylabel("Success Rate (%)", color="#9EB8D6")
    ax.grid(alpha=0.18)

    # Panel 3: Max Pendulum Sway Reduction
    ax = axes[1, 0]
    ax.set_facecolor("#0E1A2E")
    ax.plot(steps, sway, color="#F59E0B", linewidth=2.6, marker="^", markersize=4)
    ax.axhline(3.0, color="#22C55E", linestyle="--", linewidth=1.3, label="Twist-Lock Sway Limit (3.0 deg)")
    ax.set_title("Peak Pendulum Sway Under Coastal Wind", color="#DCEBFF", fontweight="bold")
    ax.set_xlabel("Training Timesteps (k)", color="#9EB8D6")
    ax.set_ylabel("Peak Sway Angle (deg)", color="#9EB8D6")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(alpha=0.18)

    # Panel 4: 3-Way Controller Comparison Bar Chart
    ax = axes[1, 1]
    ax.set_facecolor("#0E1A2E")
    labels = ["Untrained\nRandom", "Naive PID\n(No Anti-Sway)", "Physical AI\nPPO (Ours)"]
    keys = ["random", "naive", "ppo"]
    vals_succ = [benchmark[k]["success_rate_pct"] for k in keys]
    colors = ["#EF4444", "#F59E0B", "#10B981"]
    bars = ax.bar(labels, vals_succ, color=colors, width=0.52, edgecolor="#E2E8F0", linewidth=0.8)
    ax.set_ylim(0, 118)
    ax.set_title("Benchmark: Twist-Lock Success Rate (Coastal Wind)", color="#DCEBFF", fontweight="bold")
    ax.set_ylabel("Success Rate (%)", color="#9EB8D6")
    ax.grid(axis="y", alpha=0.18)
    for bar, k in zip(bars, keys):
        h_val = bar.get_height()
        err = benchmark[k]["mean_final_error_cm"]
        sw = benchmark[k]["mean_max_sway_deg"]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h_val + 3.0,
            f"{h_val:.0f}%\n({err:.0f}cm | {sw:.1f}°)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#F8FAFC",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def record_headless_rollout(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    demo_opts: Dict[str, Any],
    wind_strength: float = 1.0,
    seed: int = 777,
) -> Dict[str, Any]:
    """Run one headless episode (no OpenGL/OSMesa) and capture exact MuJoCo states."""
    env = ChancaySTSEnv(
        render_mode=None,
        wind_strength=wind_strength,
        domain_randomization=False,
    )
    obs, info = env.reset(seed=seed, options=demo_opts)
    steps_log = []
    total_reward = 0.0
    for _ in range(env.max_episode_steps):
        action = policy_fn(obs)
        obs, r, term, trunc, info = env.step(action)
        total_reward += float(r)
        phase = info["phase"]
        b_mode = (
            "locked"
            if "LOCK" in phase
            else ("alert" if "COLLISION" in phase else ("aligning" if "ALIGN" in phase else "idle"))
        )
        steps_log.append(
            {
                "qpos": env.data.qpos.copy(),
                "mocap_pos": env.data.mocap_pos.copy(),
                "mocap_quat": env.data.mocap_quat.copy(),
                "wind_force": env._wind_force.copy(),
                "beacon_mode": b_mode,
                "info": dict(info),
            }
        )
        if term or trunc:
            break
    env.close()
    summary = dict(info)
    summary["total_reward"] = round(total_reward, 2)
    return {"options": demo_opts, "steps": steps_log, "summary": summary}


def train_and_evaluate(
    total_timesteps: int = 350_000,
    n_envs: int = 8,
    wind_strength: float = 1.0,
    output_dir: str | Path = "outputs",
    seed: int = 42,
    use_subproc: bool = True,
    render_videos: bool = False,
    render_width: int = 960,
    render_height: int = 540,
) -> Dict[str, Any]:
    """Full end-to-end training, 3-way evaluation, plots, and HD showcase videos."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # SB3 MlpPolicy is ~2x faster on CPU than GPU (avoids tiny-tensor PCIe overhead); GPU is used for EGL 3D rendering
    device = "cpu"
    print(f"=== ChancayPort-RoboGym Training | Policy Device: CPU (Fast MLP) | Envs: {n_envs} | Steps: {total_timesteps:,} ===", flush=True)

    env_fns = [make_env_fn(seed + i * 17, wind_strength=wind_strength) for i in range(n_envs)]
    if use_subproc and n_envs > 1:
        try:
            start_method = "forkserver" if os.name != "nt" else "spawn"
            vec_env = SubprocVecEnv(env_fns, start_method=start_method)
        except Exception:
            vec_env = DummyVecEnv(env_fns)
    else:
        vec_env = DummyVecEnv(env_fns)
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    # Smooth linear LR schedule from 3e-4 -> 3e-5
    def lr_schedule(progress_remaining: float) -> float:
        return 3e-5 + (3e-4 - 3e-5) * progress_remaining

    n_steps_per_env = max(256, 4096 // max(1, n_envs))
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=lr_schedule,
        n_steps=n_steps_per_env,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh),
        verbose=0,
        seed=seed,
        device=device,
    )

    log_interval = max(10_000, total_timesteps // 15)
    callback = ChancayMetricsCallback(log_path=out / "training_metrics.json", eval_interval=log_interval)
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    train_seconds = round(time.time() - t0, 1)

    model_path = out / "ppo_chancay_sts"
    norm_path = out / "vec_normalize.pkl"
    model.save(str(model_path))
    vec_env.save(str(norm_path))
    vec_env.close()
    print(f"Saved trained model to {model_path}.zip in {train_seconds}s", flush=True)

    # Reload VecNormalize cleanly in eval mode
    eval_dummy = DummyVecEnv([make_env_fn(seed + 999, wind_strength=wind_strength)])
    eval_norm = VecNormalize.load(str(norm_path), eval_dummy)
    eval_norm.training = False
    eval_norm.norm_reward = False

    print("Running 3-way benchmark (Untrained vs Naive PID vs Physical AI PPO)...", flush=True)
    benchmark = {
        "random": evaluate_policy_suite(None, None, "random", n_episodes=12, wind_strength=wind_strength),
        "naive": evaluate_policy_suite(None, None, "naive", n_episodes=12, wind_strength=wind_strength),
        "ppo": evaluate_policy_suite(model, eval_norm, "ppo", n_episodes=15, wind_strength=wind_strength),
    }
    (out / "benchmark_summary.json").write_text(
        json.dumps({"train_seconds": train_seconds, "device": device, "benchmark": benchmark}, indent=2),
        encoding="utf-8",
    )
    plot_training_dashboard(callback.history, benchmark, out / "training_dashboard.png")

    # Save exact headless rollouts so render_videos.py can render HD MP4s in a clean process
    demo_opts = {
        "init_gantry_x": -2.6,
        "init_trolley_y": -9.5,
        "init_hoist_z": 12.2,
        "target_x": 2.4,
        "target_y": 10.5,
        "mass_tons": 20.0,
    }
    naive = NaiveCraneController()
    naive.reset()
    naive_rollout = record_headless_rollout(
        lambda o: naive.predict(o)[0], demo_opts, wind_strength=wind_strength, seed=777
    )

    def ppo_policy(o: np.ndarray) -> np.ndarray:
        act, _ = model.predict(eval_norm.normalize_obs(o), deterministic=True)
        return act

    ppo_rollout = record_headless_rollout(
        ppo_policy, demo_opts, wind_strength=wind_strength, seed=777
    )
    with (out / "demo_rollouts.pkl").open("wb") as f:
        pickle.dump(
            {"wind_strength": wind_strength, "naive": naive_rollout, "ppo": ppo_rollout},
            f,
        )
    print(
        f"Demo Rollout Summaries | Naive: {naive_rollout['summary']['phase']} "
        f"(err={naive_rollout['summary']['alignment_error_cm']}cm, max_sway={naive_rollout['summary']['max_sway_deg']}deg) | "
        f"PPO: {ppo_rollout['summary']['phase']} "
        f"(err={ppo_rollout['summary']['alignment_error_cm']}cm, max_sway={ppo_rollout['summary']['max_sway_deg']}deg)",
        flush=True,
    )

    if render_videos:
        print("Rendering HD Megapuerto de Chancay showcase & Before/After comparison videos...", flush=True)
        render_env = ChancaySTSEnv(
            render_mode="rgb_array",
            camera_name="hero_port",
            render_width=render_width,
            render_height=render_height,
            wind_strength=wind_strength,
            domain_randomization=False,
        )
        naive.reset()
        naive_frames, _ = record_rollout_video(
            render_env,
            lambda o: naive.predict(o)[0],
            out / "baseline_naive_pid.mp4",
            seed=777,
            options=demo_opts,
            camera_name="hero_port",
            agent_label="NAIVE PID (NO ANTI-SWAY)",
            accent_color=(245, 158, 11),
            include_spreader_pip=True,
            include_departure=False,
        )
        ppo_frames, _ = record_rollout_video(
            render_env,
            ppo_policy,
            out / "trained_hero_chancay.mp4",
            seed=777,
            options=demo_opts,
            camera_name="hero_port",
            agent_label="PHYSICAL AI RL (PPO)",
            accent_color=(16, 220, 155),
            include_spreader_pip=True,
            include_departure=True,
        )
        record_rollout_video(
            render_env,
            ppo_policy,
            out / "trained_side_profile.mp4",
            seed=777,
            options=demo_opts,
            camera_name="side_profile",
            agent_label="PHYSICAL AI RL (PPO) - SIDE",
            accent_color=(56, 189, 248),
            include_spreader_pip=False,
            include_departure=True,
        )
        build_side_by_side_video(naive_frames, ppo_frames, out / "comparison_before_after.mp4")
        render_env.close()

    eval_dummy.close()
    return benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Physical AI PPO on ChancayPort-RoboGym")
    parser.add_argument("--timesteps", type=int, default=350_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--wind", type=float, default=1.0)
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-subproc", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    res = train_and_evaluate(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        wind_strength=args.wind,
        output_dir=args.out,
        seed=args.seed,
        use_subproc=not args.no_subproc,
        render_videos=not args.no_video,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
