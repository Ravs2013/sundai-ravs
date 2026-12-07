"""Vectorized PPO Trainer, Best-Model Evaluator & Multi-Scenario Benchmark Suite.

Trains a single Cargo-Aware & Wind-Aware Physical AI PPO policy across all 5
cargo types (Standard, Liquid ISO-Tank, Fragile Glass, Foamy, Empty) and all 4
wind regimes (Continuous, Turbulent, Variable, Calm), keeping the highest-efficacy
checkpoint automatically.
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

from chancay_robogym.env import CARGO_KEYS, ChancaySTSEnv, NaiveCraneController, ResidualPLCWrapper

SCENARIO_SUITE: List[Dict[str, Any]] = [
    {
        "id": "estandar_continuo",
        "label": "Estandar\nViento Continuo",
        "cargo_type": "estandar",
        "wind_regime": "continuous",
        "wind_angle_deg": 40.0,
        "wind_base_mag": 3.4,
    },
    {
        "id": "vidrio_continuo",
        "label": "Vidrio Fragil\nViento Continuo",
        "cargo_type": "vidrio_fragil",
        "wind_regime": "continuous",
        "wind_angle_deg": 145.0,
        "wind_base_mag": 3.0,
    },
    {
        "id": "liquido_variable",
        "label": "Liquido ISO-Tank\nViento Variable",
        "cargo_type": "liquido",
        "wind_regime": "variable",
        "wind_angle_deg": 20.0,
        "wind_base_mag": 3.3,
    },
    {
        "id": "espumoso_turbulento",
        "label": "Espumoso Ligero\nTurbulento",
        "cargo_type": "espumoso",
        "wind_regime": "turbulent",
        "wind_angle_deg": 230.0,
        "wind_base_mag": 3.2,
    },
    {
        "id": "vacio_turbulento",
        "label": "Vacio (4.8t)\nRafagas Fuertes",
        "cargo_type": "vacio",
        "wind_regime": "turbulent",
        "wind_angle_deg": 310.0,
        "wind_base_mag": 3.5,
    },
]


def make_env_fn(seed: int, wind_strength: float = 1.0, domain_randomization: bool = True):
    def _init():
        base_env = ChancaySTSEnv(
            render_mode=None,
            wind_strength=wind_strength,
            wind_regime="random",
            cargo_type="random",
            domain_randomization=domain_randomization,
        )
        env = ResidualPLCWrapper(base_env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _init


def _eval_deterministic(
    model: PPO,
    vec_norm: VecNormalize,
    n_episodes: int = 15,
    wind_strength: float = 1.0,
    base_seed: int = 2000,
) -> Dict[str, float]:
    """Fast headless deterministic evaluation covering all 5 cargo types."""
    env = ResidualPLCWrapper(
        ChancaySTSEnv(render_mode=None, wind_strength=wind_strength, domain_randomization=True)
    )
    obs_rms = vec_norm.obs_rms
    clip_obs = vec_norm.clip_obs
    eps = vec_norm.epsilon

    rewards, successes, integrities, collisions = [], [], [], []
    for i in range(n_episodes):
        cargo = CARGO_KEYS[i % len(CARGO_KEYS)]
        obs, info = env.reset(seed=base_seed + i, options={"cargo_type": cargo})
        ep_r = 0.0
        for _ in range(env.unwrapped.max_episode_steps):
            norm_obs = np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + eps), -clip_obs, clip_obs).astype(np.float32)
            act, _ = model.predict(norm_obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ep_r += float(r)
            if term or trunc:
                break
        rewards.append(ep_r)
        successes.append(1.0 if info["is_success"] else 0.0)
        integrities.append(float(info["integrity_pct"]))
        collisions.append(1.0 if info["collision"] else 0.0)
    env.close()
    return {
        "eval_reward": round(float(np.mean(rewards)), 2),
        "eval_success_pct": round(100.0 * float(np.mean(successes)), 1),
        "eval_integrity_pct": round(float(np.mean(integrities)), 1),
        "eval_collision_pct": round(100.0 * float(np.mean(collisions)), 1),
    }


class ChancayBestEvalCallback(BaseCallback):
    """Logs training metrics & saves the best evaluated PPO + VecNormalize checkpoint."""

    def __init__(
        self,
        out_dir: Path,
        vec_env: VecNormalize,
        wind_strength: float = 1.0,
        log_interval: int = 35_000,
        eval_interval: int = 70_000,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.out_dir = out_dir
        self.vec_env = vec_env
        self.wind_strength = wind_strength
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.history: List[Dict[str, float]] = []
        self._ep_rewards: List[float] = []
        self._ep_successes: List[float] = []
        self._ep_max_sways: List[float] = []
        self._ep_collisions: List[float] = []
        self._ep_integrities: List[float] = []
        self._ep_times: List[float] = []
        self._last_log = 0
        self._last_eval = 0
        self._best_score = (-1.0, -1e9)
        self.best_step = 0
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
                self._ep_integrities.append(float(info.get("integrity_pct", 100.0)))
                self._ep_times.append(float(info.get("sim_time_s", 0.0)))

        if self.num_timesteps - self._last_log >= self.log_interval and self._ep_rewards:
            self._last_log = self.num_timesteps
            w = min(50, len(self._ep_rewards))
            entry = {
                "timesteps": int(self.num_timesteps),
                "elapsed_s": round(time.time() - self._t0, 1),
                "mean_reward": round(float(np.mean(self._ep_rewards[-w:])), 2),
                "success_rate_pct": round(100.0 * float(np.mean(self._ep_successes[-w:])), 1),
                "mean_integrity_pct": round(float(np.mean(self._ep_integrities[-w:])), 1),
                "mean_max_sway_deg": round(float(np.mean(self._ep_max_sways[-w:])), 2),
                "collision_rate_pct": round(100.0 * float(np.mean(self._ep_collisions[-w:])), 1),
                "mean_cycle_s": round(float(np.mean(self._ep_times[-w:])), 2),
            }
            self.history.append(entry)
            (self.out_dir / "training_metrics.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
            if self.verbose:
                print(
                    f"[Step {entry['timesteps']:>7,d} | {entry['elapsed_s']:5.1f}s] "
                    f"Reward: {entry['mean_reward']:7.1f} | "
                    f"Eficacia: {entry['success_rate_pct']:5.1f}% | "
                    f"Integridad: {entry['mean_integrity_pct']:5.1f}% | "
                    f"MaxSway: {entry['mean_max_sway_deg']:4.2f} deg | "
                    f"Ciclo: {entry['mean_cycle_s']:4.1f}s",
                    flush=True,
                )

        if self.num_timesteps - self._last_eval >= self.eval_interval:
            self._last_eval = self.num_timesteps
            ev = _eval_deterministic(self.model, self.vec_env, n_episodes=15, wind_strength=self.wind_strength)
            score = (ev["eval_success_pct"], ev["eval_reward"])
            if score > self._best_score:
                self._best_score = score
                self.best_step = int(self.num_timesteps)
                self.model.save(str(self.out_dir / "ppo_chancay_sts"))
                self.vec_env.save(str(self.out_dir / "vec_normalize.pkl"))
                if self.verbose:
                    print(
                        f"  >>> [NEW BEST CHECKPOINT @ {self.best_step:,d}] "
                        f"Eval Eficacia: {ev['eval_success_pct']:.1f}% | "
                        f"Integridad: {ev['eval_integrity_pct']:.1f}% | "
                        f"Reward: {ev['eval_reward']:.1f}",
                        flush=True,
                    )
        return True


def evaluate_policy_suite(
    model: Optional[PPO],
    vec_norm: Optional[VecNormalize],
    controller_type: str,
    n_episodes: int = 25,
    wind_strength: float = 1.0,
    base_seed: int = 3000,
    fixed_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a controller across identical diverse Chancay cargo & wind scenarios."""
    base_env = ChancaySTSEnv(render_mode=None, wind_strength=wind_strength, domain_randomization=True)
    env = ResidualPLCWrapper(base_env) if controller_type == "ppo" else base_env
    naive = NaiveCraneController()

    rewards, successes, collisions, max_sways, final_errs, cycle_times, integrities, peak_accs = (
        [], [], [], [], [], [], [], []
    )
    for i in range(n_episodes):
        opts = dict(fixed_options) if fixed_options else {"cargo_type": CARGO_KEYS[i % len(CARGO_KEYS)]}
        obs, info = env.reset(seed=base_seed + i, options=opts)
        naive.reset()
        ep_rew = 0.0
        for _ in range(base_env.max_episode_steps):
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
        integrities.append(float(info["integrity_pct"]))
        peak_accs.append(float(info["peak_accel_ms2"]))

    env.close()
    return {
        "controller": controller_type,
        "episodes": n_episodes,
        "mean_reward": round(float(np.mean(rewards)), 2),
        "success_rate_pct": round(100.0 * float(np.mean(successes)), 1),
        "mean_integrity_pct": round(float(np.mean(integrities)), 1),
        "collision_rate_pct": round(100.0 * float(np.mean(collisions)), 1),
        "mean_max_sway_deg": round(float(np.mean(max_sways)), 2),
        "mean_peak_accel_ms2": round(float(np.mean(peak_accs)), 2),
        "mean_final_error_cm": round(float(np.mean(final_errs)), 1),
        "mean_cycle_time_s": round(float(np.mean(cycle_times)), 2),
    }


def record_headless_rollout(
    policy_fn: Callable[[np.ndarray], np.ndarray],
    demo_opts: Dict[str, Any],
    wind_strength: float = 1.0,
    seed: int = 777,
    use_residual: bool = False,
) -> Dict[str, Any]:
    """Run one headless episode (zero OpenGL) and capture full MuJoCo trajectory + streamlines."""
    base_env = ChancaySTSEnv(
        render_mode=None,
        wind_strength=wind_strength,
        domain_randomization=False,
    )
    env = ResidualPLCWrapper(base_env) if use_residual else base_env
    obs, info = env.reset(seed=seed, options=demo_opts)
    steps_log = []
    total_reward = 0.0
    for _ in range(base_env.max_episode_steps):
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
                "qpos": base_env.data.qpos.copy(),
                "mocap_pos": base_env.data.mocap_pos.copy(),
                "mocap_quat": base_env.data.mocap_quat.copy(),
                "wind_force": base_env._wind_force.copy(),
                "wind_regime": base_env._wind_regime,
                "stream_pos": base_env._stream_pos.copy(),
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


def plot_training_dashboard(
    history: List[Dict[str, float]],
    benchmark: Dict[str, Dict[str, Any]],
    scenario_results: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Create a clean corporate dark-slate 4-panel KPI & Scenario Efficacy Dashboard PNG."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), facecolor="#0C1118")
    fig.suptitle(
        "CHANCAYPORT-ROBOGYM  |  Validacion Physical AI PPO (5 Tipos de Carga x 4 Regimenes de Viento)",
        fontsize=14,
        fontweight="bold",
        color="#F1F5F9",
        y=0.97,
    )

    steps = [h["timesteps"] / 1000.0 for h in history] if history else [0]
    rewards = [h["mean_reward"] for h in history] if history else [0]
    succ = [h["success_rate_pct"] for h in history] if history else [0]
    integ = [h.get("mean_integrity_pct", 100.0) for h in history] if history else [100]

    # Panel 1: Episode Reward Learning Curve
    ax = axes[0, 0]
    ax.set_facecolor("#111824")
    ax.plot(steps, rewards, color="#3B82F6", linewidth=2.5, marker="o", markersize=4)
    ax.fill_between(steps, rewards, min(rewards) - 10, color="#3B82F6", alpha=0.14)
    ax.set_title("Curva de Aprendizaje PPO (Retorno Medio)", color="#E2E8F0", fontweight="bold")
    ax.set_xlabel("Pasos de Entrenamiento (k)", color="#94A3B8")
    ax.set_ylabel("Retorno por Episodio", color="#94A3B8")
    ax.grid(alpha=0.15)

    # Panel 2: Efficacy (Twist-Lock %) & Cargo Integrity (%)
    ax = axes[0, 1]
    ax.set_facecolor("#111824")
    ax.plot(steps, succ, color="#22C55E", linewidth=2.6, marker="s", markersize=4, label="Eficacia Descarga Twist-Lock (%)")
    ax.plot(steps, integ, color="#93C5FD", linewidth=2.0, linestyle="--", label="Integridad de Carga (%)")
    ax.fill_between(steps, succ, 0, color="#22C55E", alpha=0.13)
    ax.set_ylim(-2, 108)
    ax.set_title("Eficacia Real de Descarga e Integridad de Carga", color="#E2E8F0", fontweight="bold")
    ax.set_xlabel("Pasos de Entrenamiento (k)", color="#94A3B8")
    ax.set_ylabel("Porcentaje (%)", color="#94A3B8")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(alpha=0.15)

    # Panel 3: 3-Way Controller Comparison (Success Rate & Integrity)
    ax = axes[1, 0]
    ax.set_facecolor("#111824")
    labels = ["Aleatorio\n(Sin Entrenar)", "PID Clasico\n(Sin Anti-Sway)", "Physical AI\nPPO (Nuestro)"]
    keys = ["random", "naive", "ppo"]
    x = np.arange(len(keys))
    w_bar = 0.34
    vals_succ = [benchmark[k]["success_rate_pct"] for k in keys]
    vals_int = [benchmark[k]["mean_integrity_pct"] for k in keys]
    b1 = ax.bar(x - w_bar / 2, vals_succ, width=w_bar, color=["#64748B", "#D97706", "#16A34A"], label="Eficacia Twist-Lock (%)")
    b2 = ax.bar(x + w_bar / 2, vals_int, width=w_bar, color=["#334155", "#92400E", "#2563EB"], label="Integridad de Carga (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#E2E8F0")
    ax.set_ylim(0, 120)
    ax.set_title("Comparativa 3 Controladores (25 Episodios Multi-Carga)", color="#E2E8F0", fontweight="bold")
    ax.set_ylabel("Porcentaje (%)", color="#94A3B8")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.15)
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 2.2, f"{hv:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#F8FAFC")

    # Panel 4: Per-Scenario Efficacy & Integrity Matrix (5 Coach Scenarios)
    ax = axes[1, 1]
    ax.set_facecolor("#111824")
    sc_labels = [s["label"] for s in scenario_results]
    sc_succ = [s["success_rate_pct"] for s in scenario_results]
    sc_int = [s["mean_integrity_pct"] for s in scenario_results]
    y = np.arange(len(sc_labels))
    h_bar = 0.36
    ax.barh(y + h_bar / 2, sc_succ, height=h_bar, color="#16A34A", label="Eficacia Descarga (%)")
    ax.barh(y - h_bar / 2, sc_int, height=h_bar, color="#3B82F6", label="Integridad Carga (%)")
    ax.set_yticks(y)
    ax.set_yticklabels(sc_labels, color="#E2E8F0", fontsize=8.5)
    ax.set_xlim(0, 118)
    ax.invert_yaxis()
    ax.set_title("Desempeno PPO por Tipo de Carga y Regimen de Viento", color="#E2E8F0", fontweight="bold", pad=22)
    ax.set_xlabel("Porcentaje (%)", color="#94A3B8")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.15)
    for idx_s, (sv, iv) in enumerate(zip(sc_succ, sc_int)):
        ax.text(sv + 1.5, idx_s + h_bar / 2, f"{sv:.0f}%", va="center", fontsize=8.5, fontweight="bold", color="#BBF7D0")
        ax.text(iv + 1.5, idx_s - h_bar / 2, f"{iv:.0f}%", va="center", fontsize=8.5, fontweight="bold", color="#BFDBFE")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_and_evaluate(
    total_timesteps: int = 700_000,
    n_envs: int = 8,
    wind_strength: float = 1.0,
    output_dir: str | Path = "outputs",
    seed: int = 42,
    use_subproc: bool = True,
) -> Dict[str, Any]:
    """Train Cargo- & Wind-Aware PPO, select best checkpoint, benchmark & save rollouts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    print(f"=== ChancayPort-RoboGym v2 (Multi-Wind + 5 Cargos) | Device: CPU | Envs: {n_envs} | Steps: {total_timesteps:,} ===", flush=True)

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

    def lr_schedule(progress_remaining: float) -> float:
        return 1.5e-5 + (3.2e-4 - 1.5e-5) * progress_remaining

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
        ent_coef=0.004,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh),
        verbose=0,
        seed=seed,
        device=device,
    )

    log_interval = max(20_000, total_timesteps // 12)
    eval_interval = max(60_000, total_timesteps // 4)
    callback = ChancayBestEvalCallback(
        out_dir=out,
        vec_env=vec_env,
        wind_strength=wind_strength,
        log_interval=log_interval,
        eval_interval=eval_interval,
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    train_seconds = round(time.time() - t0, 1)

    model_path = out / "ppo_chancay_sts"
    norm_path = out / "vec_normalize.pkl"
    # Save final if no best checkpoint beat baseline yet
    if not (out / "ppo_chancay_sts.zip").exists():
        model.save(str(model_path))
        vec_env.save(str(norm_path))
    else:
        # Also evaluate final weights and keep whichever is better
        final_ev = _eval_deterministic(model, vec_env, n_episodes=15, wind_strength=wind_strength)
        if (final_ev["eval_success_pct"], final_ev["eval_reward"]) >= callback._best_score:
            model.save(str(model_path))
            vec_env.save(str(norm_path))
            callback.best_step = total_timesteps
    vec_env.close()
    print(f"Training completed in {train_seconds}s | Best checkpoint from step {callback.best_step:,}", flush=True)

    # Reload BEST saved model & VecNormalize cleanly in eval mode
    eval_dummy = DummyVecEnv([make_env_fn(seed + 999, wind_strength=wind_strength)])
    eval_norm = VecNormalize.load(str(norm_path), eval_dummy)
    eval_norm.training = False
    eval_norm.norm_reward = False
    best_model = PPO.load(str(model_path), device="cpu")

    print("Running Global 3-Way Benchmark (25 episodes across all 5 cargo types & 4 wind regimes)...", flush=True)
    benchmark = {
        "random": evaluate_policy_suite(None, None, "random", n_episodes=15, wind_strength=wind_strength),
        "naive": evaluate_policy_suite(None, None, "naive", n_episodes=15, wind_strength=wind_strength),
        "ppo": evaluate_policy_suite(best_model, eval_norm, "ppo", n_episodes=25, wind_strength=wind_strength),
    }

    print("Running 5-Scenario Breakdown (Standard, Fragile Glass, Liquid ISO-Tank, Foamy, Empty)...", flush=True)
    scenario_results = []
    for idx_s, sc in enumerate(SCENARIO_SUITE):
        sc_opts = {
            "cargo_type": sc["cargo_type"],
            "wind_regime": sc["wind_regime"],
            "wind_angle_deg": sc["wind_angle_deg"],
            "wind_base_mag": sc["wind_base_mag"],
        }
        res_sc = evaluate_policy_suite(
            best_model,
            eval_norm,
            "ppo",
            n_episodes=8,
            wind_strength=wind_strength,
            base_seed=5000 + idx_s * 100,
            fixed_options=sc_opts,
        )
        res_sc["id"] = sc["id"]
        res_sc["label"] = sc["label"]
        scenario_results.append(res_sc)
        print(
            f"  Scenario [{sc['id']:<20s}] Eficacia: {res_sc['success_rate_pct']:5.1f}% | "
            f"Integridad: {res_sc['mean_integrity_pct']:5.1f}% | "
            f"MaxSway: {res_sc['mean_max_sway_deg']:4.2f} deg | "
            f"PeakAcc: {res_sc['mean_peak_accel_ms2']:4.2f} m/s2",
            flush=True,
        )

    summary_payload = {
        "train_seconds": train_seconds,
        "best_checkpoint_step": callback.best_step,
        "benchmark": benchmark,
        "scenarios": scenario_results,
    }
    (out / "benchmark_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    plot_training_dashboard(callback.history, benchmark, scenario_results, out / "training_dashboard.png")

    # Record 5 distinct headless demo rollouts for isolated HD video rendering
    def ppo_policy(o: np.ndarray) -> np.ndarray:
        act, _ = best_model.predict(eval_norm.normalize_obs(o), deterministic=True)
        return act

    base_opts = {
        "init_gantry_x": -2.4,
        "init_trolley_y": -9.5,
        "init_hoist_z": 12.2,
        "target_x": 2.2,
        "target_y": 10.5,
        "cargo_type": "estandar",
        "wind_regime": "turbulent",
        "wind_angle_deg": 40.0,
        "wind_base_mag": 3.2,
    }
    naive = NaiveCraneController()
    naive.reset()
    rollouts = {
        "wind_strength": wind_strength,
        "naive": record_headless_rollout(lambda o: naive.predict(o)[0], base_opts, wind_strength=wind_strength, seed=777, use_residual=False),
        "ppo": record_headless_rollout(ppo_policy, base_opts, wind_strength=wind_strength, seed=777, use_residual=True),
        "case_fragile": record_headless_rollout(
            ppo_policy,
            {
                "init_gantry_x": -2.0, "init_trolley_y": -9.5, "init_hoist_z": 12.0,
                "target_x": 1.8, "target_y": 10.5,
                "cargo_type": "vidrio_fragil", "wind_regime": "continuous",
                "wind_angle_deg": 150.0, "wind_base_mag": 3.0,
            },
            wind_strength=wind_strength,
            seed=801,
            use_residual=True,
        ),
        "case_liquid": record_headless_rollout(
            ppo_policy,
            {
                "init_gantry_x": 2.2, "init_trolley_y": -9.5, "init_hoist_z": 12.2,
                "target_x": -2.0, "target_y": 10.5,
                "cargo_type": "liquido", "wind_regime": "variable",
                "wind_angle_deg": 25.0, "wind_base_mag": 3.2,
            },
            wind_strength=wind_strength,
            seed=802,
            use_residual=True,
        ),
        "case_empty": record_headless_rollout(
            ppo_policy,
            {
                "init_gantry_x": -2.2, "init_trolley_y": -9.5, "init_hoist_z": 12.0,
                "target_x": 2.4, "target_y": 10.5,
                "cargo_type": "vacio", "wind_regime": "turbulent",
                "wind_angle_deg": 300.0, "wind_base_mag": 3.4,
            },
            wind_strength=wind_strength,
            seed=803,
            use_residual=True,
        ),
    }

    with (out / "demo_rollouts.pkl").open("wb") as f:
        pickle.dump(rollouts, f)

    for k in ("naive", "ppo", "case_fragile", "case_liquid", "case_empty"):
        s = rollouts[k]["summary"]
        print(
            f"  Demo [{k:<12s}] {s['phase']:<20s} | Carga: {s['cargo_label']:<18s} | "
            f"Viento: {s['wind_regime']:<10s} | Integridad: {s['integrity_pct']:5.1f}% | "
            f"MaxSway: {s['max_sway_deg']:4.2f} deg",
            flush=True,
        )

    eval_dummy.close()
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Cargo & Multi-Wind Physical AI PPO")
    parser.add_argument("--timesteps", type=int, default=700_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--wind", type=float, default=1.0)
    parser.add_argument("--out", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-subproc", action="store_true")
    parser.add_argument("--no-video", action="store_true")  # kept for CLI compatibility
    args = parser.parse_args()

    res = train_and_evaluate(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        wind_strength=args.wind,
        output_dir=args.out,
        seed=args.seed,
        use_subproc=not args.no_subproc,
    )
    print(json.dumps(res["benchmark"], indent=2))


if __name__ == "__main__":
    main()
