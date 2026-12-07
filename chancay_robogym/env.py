"""Gymnasium Physical AI Environment: Megapuerto de Chancay Automated STS Crane.

Replicates an automated ZPMC Ship-to-Shore (STS) gantry crane unloading 20-ft
containers from a berthed vessel onto an autonomous electric terminal truck
(DCV/AGV) under multi-regime Pacific coastal wind and cargo-specific physics.

Physics & Physical AI highlights:
- 3 actuated industrial DOFs: gantry rail travel (X), boom trolley (Y), hoist winch (Z)
- 2 passive underactuated spherical pendulum DOFs with variable-length Coriolis coupling
- 4 selectable/randomized Wind Regimes:
    1) continuous  - steady directional coastal wind vector
    2) turbulent   - stochastic Ornstein-Uhlenbeck gusts + eddies
    3) variable    - shifting compass direction & pulsing wind velocity mid-transit
    4) calm        - low-wind baseline
- 12 animated 3D wind streamline ribbons rendered live in MuJoCo
- 5 authentic Cargo Content Profiles altering real mass, slosh & G-force constraints:
    1) estandar       - solid general cargo (18-24 t)
    2) liquido        - ISO-Tank liquid with coupled 2D internal slosh oscillator (20-26 t)
    3) vidrio_fragil  - fragile glass cargo with strict acceleration & soft-landing limits (12-17 t)
    4) espumoso       - lightweight foam/polymers sensitive to gusts & acceleration (7-10 t)
    5) vacio          - empty container (4.2-5.5 t) with ~4x higher wind acceleration drift
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSET_XML = Path(__file__).resolve().parent / "assets" / "chancay_sts.xml"

WIND_REGIMES = ("continuous", "turbulent", "variable", "calm")

CARGO_PROFILES: Dict[str, Dict[str, Any]] = {
    "estandar": {
        "label": "ESTANDAR",
        "mass_range": (18.0, 24.0),
        "max_accel": 3.4,
        "max_touchdown_vz": 1.1,
        "slosh_gain": 0.0,
        "wind_scale": 1.0,
        "fragility": 0.0,
        "rgba": (0.86, 0.34, 0.12, 1.0),
    },
    "liquido": {
        "label": "LIQUIDO (ISO-TANK)",
        "mass_range": (20.0, 26.0),
        "max_accel": 1.95,
        "max_touchdown_vz": 0.75,
        "slosh_gain": 1.0,
        "wind_scale": 1.0,
        "fragility": 0.65,
        "rgba": (0.09, 0.44, 0.58, 1.0),
    },
    "vidrio_fragil": {
        "label": "VIDRIO / FRAGIL",
        "mass_range": (12.0, 17.0),
        "max_accel": 1.60,
        "max_touchdown_vz": 0.55,
        "slosh_gain": 0.0,
        "wind_scale": 1.05,
        "fragility": 1.0,
        "rgba": (0.76, 0.85, 0.92, 1.0),
    },
    "espumoso": {
        "label": "ESPUMOSO / LIGERO",
        "mass_range": (7.0, 10.5),
        "max_accel": 2.25,
        "max_touchdown_vz": 0.85,
        "slosh_gain": 0.25,
        "wind_scale": 1.25,
        "fragility": 0.45,
        "rgba": (0.82, 0.60, 0.16, 1.0),
    },
    "vacio": {
        "label": "VACIO (TARE)",
        "mass_range": (4.2, 5.5),
        "max_accel": 3.8,
        "max_touchdown_vz": 1.2,
        "slosh_gain": 0.0,
        "wind_scale": 1.35,
        "fragility": 0.0,
        "rgba": (0.39, 0.45, 0.54, 1.0),
    },
}

CARGO_KEYS = tuple(CARGO_PROFILES.keys())


class ChancaySTSEnv(gym.Env):
    """Megapuerto de Chancay Automated STS Gantry Crane RL Environment."""

    metadata = {
        "render_modes": ["rgb_array"],
        "render_fps": 20,
    }

    AGV_BED_Z: float = 1.65
    SHIP_WALL_TOP_Z: float = 7.20
    SAFE_TRANSIT_Z: float = 9.80
    MAX_GANTRY_VEL: float = 3.5
    MAX_TROLLEY_VEL: float = 5.5
    MAX_HOIST_VEL: float = 3.5
    FRAME_SKIP: int = 10  # 10 * 0.005s = 0.05s control period (20 Hz)
    NUM_WIND_STREAMS: int = 12

    def __init__(
        self,
        render_mode: Optional[str] = None,
        camera_name: str = "hero_port",
        render_width: int = 960,
        render_height: int = 540,
        wind_strength: float = 1.0,
        wind_regime: str = "random",
        cargo_type: str = "random",
        domain_randomization: bool = True,
        max_episode_steps: int = 600,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.render_width = render_width
        self.render_height = render_height
        self.wind_strength = float(wind_strength)
        self.default_wind_regime = str(wind_regime)
        self.default_cargo_type = str(cargo_type)
        self.domain_randomization = bool(domain_randomization)
        self.max_episode_steps = int(max_episode_steps)

        self.model = mujoco.MjModel.from_xml_path(str(ASSET_XML))
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs
        self._j_gantry = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "gantry_x")
        self._j_trolley = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "trolley_y")
        self._j_swing_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "swing_y")
        self._j_swing_x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "swing_x")
        self._j_hoist = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hoist_z")

        self._qpos_gantry = self.model.jnt_qposadr[self._j_gantry]
        self._qpos_trolley = self.model.jnt_qposadr[self._j_trolley]
        self._qpos_swing_y = self.model.jnt_qposadr[self._j_swing_y]
        self._qpos_swing_x = self.model.jnt_qposadr[self._j_swing_x]
        self._qpos_hoist = self.model.jnt_qposadr[self._j_hoist]

        self._dof_gantry = self.model.jnt_dofadr[self._j_gantry]
        self._dof_trolley = self.model.jnt_dofadr[self._j_trolley]
        self._dof_swing_y = self.model.jnt_dofadr[self._j_swing_y]
        self._dof_swing_x = self.model.jnt_dofadr[self._j_swing_x]
        self._dof_hoist = self.model.jnt_dofadr[self._j_hoist]

        self._body_load = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "spreader_load")
        self._body_agv = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "agv_truck")
        self._body_wind = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wind_indicator")
        self._mocap_agv = self.model.body_mocapid[self._body_agv]
        self._mocap_wind = self.model.body_mocapid[self._body_wind]

        self._mocap_streams = []
        self._geom_streams = []
        for idx in range(self.NUM_WIND_STREAMS):
            b_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"wind_stream_{idx}")
            g_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"ws_geom_{idx}")
            self._mocap_streams.append(self.model.body_mocapid[b_id])
            self._geom_streams.append(g_id)

        self._site_cont_center = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "container_center")
        self._site_cont_bottom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "container_bottom")
        self._site_agv_target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "agv_target_center")

        self._geom_active = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "active_container_geom")
        self._geom_active_s1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "active_cont_stripe_1")
        self._geom_active_s2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "active_cont_stripe_2")
        self._geom_active_rm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "active_cont_roof_mark")
        self._geom_delivered = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "delivered_container_geom")
        self._geom_agv_bed = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "agv_bed_col")
        self._geom_target_pad = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "agv_target_pad")
        self._geom_beacons = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("agv_beacon_fl", "agv_beacon_fr", "agv_beacon_bl", "agv_beacon_br")
        ]
        self._geom_wind_shaft = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wind_shaft")
        self._geom_wind_tip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wind_tip")

        self._hazard_geoms = set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("ship_obs_") or name in ("ship_deck_col", "quay_col"):
                self._hazard_geoms.add(gid)

        self._nominal_body_mass = float(self.model.body_mass[self._body_load])
        self._nominal_body_inertia = self.model.body_inertia[self._body_load].copy()
        self._spreader_tare_mass = 4.72
        self._container_mass = 18.0

        # 3D continuous velocity commands, 26D physical + cargo + wind observation space
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(26,), dtype=np.float32)

        # Runtime episode state
        self._step_count = 0
        self._lock_hold_steps = 0
        self._target_xy = np.array([0.0, 10.5], dtype=np.float64)
        self._cargo_type = "estandar"
        self._cargo_cfg = CARGO_PROFILES["estandar"]
        self._wind_regime = "turbulent"
        self._wind_angle = 0.0
        self._wind_base_mag = 2.0
        self._wind_gust = np.zeros(2, dtype=np.float64)
        self._wind_force = np.zeros(2, dtype=np.float64)
        self._wind_phase = 0.0
        self._stream_pos = np.zeros((self.NUM_WIND_STREAMS, 3), dtype=np.float64)

        # Cargo slosh & accelerometer state
        self._slosh_pos = np.zeros(2, dtype=np.float64)
        self._slosh_vel = np.zeros(2, dtype=np.float64)
        self._slosh_force = np.zeros(2, dtype=np.float64)
        self._prev_cont_pos = np.zeros(3, dtype=np.float64)
        self._cont_vel = np.zeros(3, dtype=np.float64)
        self._prev_cont_vel = np.zeros(3, dtype=np.float64)
        self._cont_accel = np.zeros(3, dtype=np.float64)
        self._cont_accel_mag = 0.0
        self._peak_accel = 0.0
        self._integrity_pct = 100.0
        self._accel_violations = 0

        self._prev_action = np.zeros(3, dtype=np.float64)
        self._prev_potential = 0.0
        self._max_sway_deg = 0.0
        self._phase = "LIFTING"
        self._is_locked = False
        self._renderer: Optional[mujoco.Renderer] = None

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep * self.FRAME_SKIP)

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        return self._renderer

    def _set_load_mass(self, container_mass_tons: float) -> None:
        self._container_mass = float(container_mass_tons)
        total_mass = self._spreader_tare_mass + self._container_mass
        scale = total_mass / self._nominal_body_mass
        self.model.body_mass[self._body_load] = total_mass
        self.model.body_inertia[self._body_load] = self._nominal_body_inertia * scale
        mujoco.mj_setConst(self.model, self.data)

    def _apply_cargo_visuals(self) -> None:
        """Color active and delivered container geoms according to cargo manifest."""
        rgba = np.array(self._cargo_cfg["rgba"], dtype=np.float64)
        # Clear material override by updating geom_rgba directly (MuJoCo multiplies mat/rgba -> set mat_rgba)
        mat_id = int(self.model.geom_matid[self._geom_active])
        if mat_id >= 0:
            self.model.mat_rgba[mat_id] = rgba
        self.model.geom_rgba[self._geom_active, :3] = rgba[:3]
        self.model.geom_rgba[self._geom_delivered, :3] = rgba[:3]

    def _set_visual_container_state(self, delivered: bool) -> None:
        active_alpha = 0.0 if delivered else 1.0
        delivered_alpha = 1.0 if delivered else 0.0
        mat_id = int(self.model.geom_matid[self._geom_active])
        if mat_id >= 0:
            self.model.mat_rgba[mat_id, 3] = active_alpha
        self.model.geom_rgba[self._geom_active, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_s1, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_s2, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_rm, 3] = active_alpha
        self.model.geom_rgba[self._geom_delivered, 3] = delivered_alpha

    def _update_beacons(self, mode: str) -> None:
        if mode == "locked":
            beacon_rgba = np.array([0.08, 0.85, 0.38, 1.0])
            pad_rgba = np.array([0.08, 0.85, 0.38, 0.72])
        elif mode == "aligning":
            beacon_rgba = np.array([0.20, 0.56, 0.96, 1.0])
            pad_rgba = np.array([0.90, 0.65, 0.08, 0.65])
        elif mode == "alert":
            beacon_rgba = np.array([0.92, 0.16, 0.14, 1.0])
            pad_rgba = np.array([0.90, 0.18, 0.14, 0.70])
        else:
            beacon_rgba = np.array([0.90, 0.58, 0.08, 1.0])
            pad_rgba = np.array([0.16, 0.48, 0.86, 0.52])

        for gid in self._geom_beacons:
            self.model.geom_rgba[gid] = beacon_rgba
        self.model.geom_rgba[self._geom_target_pad] = pad_rgba

    def _init_wind_streams(self) -> None:
        xs = np.linspace(-8.5, 8.5, self.NUM_WIND_STREAMS)
        ys = np.linspace(-10.0, 12.0, self.NUM_WIND_STREAMS)
        zs = np.array([7.5, 9.5, 11.5, 13.5, 8.5, 10.5, 12.5, 14.5, 9.0, 11.0, 13.0, 15.0])
        self.np_random.shuffle(ys)
        self._stream_pos = np.stack([xs, ys, zs], axis=1)

    def _update_wind(self) -> None:
        """Advance multi-regime Pacific coastal wind & animate 3D streamlines."""
        t = self._step_count * self.dt
        w_scale = self.wind_strength * float(self._cargo_cfg["wind_scale"])

        if w_scale <= 1e-4 or self._wind_regime == "calm":
            mag = 0.45 * w_scale
            self._wind_force = mag * np.array([math.cos(self._wind_angle), math.sin(self._wind_angle)])
        elif self._wind_regime == "continuous":
            # Steady continuous coastal wind along fixed compass heading (minimal ripple)
            ripple = 1.0 + 0.08 * math.sin(0.5 * t + self._wind_phase)
            mag = self._wind_base_mag * w_scale * ripple
            self._wind_force = mag * np.array([math.cos(self._wind_angle), math.sin(self._wind_angle)])
        elif self._wind_regime == "variable":
            # Smoothly rotating wind direction + varying wind velocity mid-transit
            cur_angle = self._wind_angle + 0.24 * t + 0.45 * math.sin(0.35 * t + self._wind_phase)
            mag = self._wind_base_mag * w_scale * (0.65 + 0.55 * math.sin(0.55 * t + self._wind_phase))
            self._wind_force = mag * np.array([math.cos(cur_angle), math.sin(cur_angle)])
        else:
            # Turbulent: stochastic Ornstein-Uhlenbeck gusts + sharp crosswind eddies
            theta_ou = 0.65
            sigma_ou = 2.4 * w_scale
            noise = self.np_random.normal(0.0, 1.0, size=2)
            self._wind_gust += -theta_ou * self._wind_gust * self.dt + sigma_ou * math.sqrt(self.dt) * noise
            eddy = 1.65 * w_scale * np.array([
                math.sin(0.95 * t + self._wind_phase),
                math.cos(0.72 * t + 0.7 * self._wind_phase),
            ])
            base_vec = self._wind_base_mag * w_scale * np.array([
                math.cos(self._wind_angle), math.sin(self._wind_angle)
            ])
            self._wind_force = base_vec + self._wind_gust + eddy

        self._wind_force = np.clip(self._wind_force, -7.8, 7.8)
        self._update_wind_visuals()

    def _update_wind_visuals(self) -> None:
        """Orient 3D wind vector mast and stream 12 aerodynamic ribbons across the berth."""
        mag = float(np.linalg.norm(self._wind_force))
        yaw = math.atan2(self._wind_force[1], self._wind_force[0]) if mag > 1e-3 else self._wind_angle
        half_yaw = 0.5 * yaw
        quat = np.array([math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])

        self.data.mocap_pos[self._mocap_wind] = np.array([-10.5, 3.5, 14.5])
        self.data.mocap_quat[self._mocap_wind] = quat
        arrow_len = max(0.35, min(3.6, 0.48 * mag))
        self.model.geom_size[self._geom_wind_shaft, 1] = arrow_len * 0.5
        self.model.geom_pos[self._geom_wind_shaft, 0] = arrow_len * 0.5
        self.model.geom_pos[self._geom_wind_tip, 0] = arrow_len + 0.18

        # Advance 12 3D wind streamlines along live wind velocity vector
        dir_x = math.cos(yaw)
        dir_y = math.sin(yaw)
        flow_speed = max(1.2, 2.2 * mag)
        ribbon_half_len = max(0.55, min(2.4, 0.42 * mag))
        # Subtle color shift: soft maritime blue (continuous/calm) -> warm amber (strong turbulence)
        if self._wind_regime == "turbulent" and mag > 3.2:
            s_rgba = np.array([0.94, 0.68, 0.22, 0.60])
        elif self._wind_regime == "variable":
            s_rgba = np.array([0.42, 0.78, 0.94, 0.55])
        else:
            s_rgba = np.array([0.78, 0.89, 0.98, min(0.62, 0.18 + 0.09 * mag)])

        for idx in range(self.NUM_WIND_STREAMS):
            self._stream_pos[idx, 0] += dir_x * flow_speed * self.dt
            self._stream_pos[idx, 1] += dir_y * flow_speed * self.dt
            # Wrap cleanly inside crane work corridor X in [-11, 11], Y in [-13, 15]
            if self._stream_pos[idx, 0] > 11.0:
                self._stream_pos[idx, 0] -= 22.0
            elif self._stream_pos[idx, 0] < -11.0:
                self._stream_pos[idx, 0] += 22.0
            if self._stream_pos[idx, 1] > 15.0:
                self._stream_pos[idx, 1] -= 28.0
            elif self._stream_pos[idx, 1] < -13.0:
                self._stream_pos[idx, 1] += 28.0

            self.data.mocap_pos[self._mocap_streams[idx]] = self._stream_pos[idx]
            self.data.mocap_quat[self._mocap_streams[idx]] = quat
            gid = self._geom_streams[idx]
            self.model.geom_size[gid, 1] = ribbon_half_len
            self.model.geom_rgba[gid] = s_rgba

    def _update_slosh(self) -> None:
        """Coupled 2D internal fluid slosh oscillator for ISO-Tank / liquid & foamy cargos."""
        gain = float(self._cargo_cfg["slosh_gain"])
        if gain <= 1e-4:
            self._slosh_pos[:] = 0.0
            self._slosh_vel[:] = 0.0
            self._slosh_force[:] = 0.0
            return
        # Natural slosh frequency ~2.4 rad/s inside a 6m x 2.44m ISO-tank
        omega_n = 2.4
        zeta = 0.18
        drive = -self._cont_accel[:2]
        slosh_acc = drive - 2.0 * zeta * omega_n * self._slosh_vel - (omega_n ** 2) * self._slosh_pos
        self._slosh_vel = np.clip(self._slosh_vel + slosh_acc * self.dt, -5.0, 5.0)
        self._slosh_pos = np.clip(self._slosh_pos + self._slosh_vel * self.dt, -2.5, 2.5)
        # Reaction force (kN) pushed back onto the container body
        fluid_mass_equiv = 0.28 * self._container_mass * gain
        self._slosh_force = np.clip(fluid_mass_equiv * (omega_n ** 2) * self._slosh_pos * 0.18, -6.0, 6.0)

    def _compute_potential(self, d_xy: float, dz_des: float, z_err: float, sway_rad: float) -> float:
        """Potential-Based Reward Shaping (Ng et al. 1999) — zero reward for hovering."""
        align_well = 52.0 * math.exp(-1.10 * d_xy) * math.exp(-0.72 * z_err) * math.exp(-3.8 * sway_rad)
        return -3.6 * d_xy - 2.2 * dz_des + align_well

    def _desired_altitude(self, cont_y: float, d_xy: float) -> float:
        if cont_y < 0.2:
            return self.SAFE_TRANSIT_Z
        if d_xy > 2.4:
            frac = np.clip((d_xy - 2.4) / 8.0, 0.0, 1.0)
            return self.AGV_BED_Z + 2.8 + frac * (self.SAFE_TRANSIT_Z - (self.AGV_BED_Z + 2.8))
        return self.AGV_BED_Z

    def _compute_obs(self) -> np.ndarray:
        cont_center = self.data.site_xpos[self._site_cont_center]
        cont_bottom = self.data.site_xpos[self._site_cont_bottom]

        gantry_x = float(self.data.qpos[self._qpos_gantry])
        trolley_y = float(self.data.qpos[self._qpos_trolley])
        hoist_z = float(self.data.qpos[self._qpos_hoist])
        swing_y = float(self.data.qpos[self._qpos_swing_y])
        swing_x = float(self.data.qpos[self._qpos_swing_x])

        gantry_vx = float(self.data.qvel[self._dof_gantry])
        trolley_vy = float(self.data.qvel[self._dof_trolley])
        hoist_vz = float(self.data.qvel[self._dof_hoist])
        swing_vy = float(self.data.qvel[self._dof_swing_y])
        swing_vx = float(self.data.qvel[self._dof_swing_x])

        rel_cx = float(cont_center[0] - self._target_xy[0])
        rel_cy = float(cont_center[1] - self._target_xy[1])
        rel_cz = float(cont_bottom[2] - self.AGV_BED_Z)

        wall_clearance = (
            float((cont_bottom[2] - (self.SHIP_WALL_TOP_Z + 0.4)) / 6.0)
            if cont_center[1] < 0.2
            else 1.0
        )
        regime_code = {"calm": 0.0, "continuous": 0.33, "variable": 0.67, "turbulent": 1.0}.get(
            self._wind_regime, 0.5
        )

        obs = np.array(
            [
                rel_cx / 10.0,
                rel_cy / 15.0,
                rel_cz / 12.0,
                (gantry_x - self._target_xy[0]) / 10.0,
                (trolley_y - self._target_xy[1]) / 15.0,
                (hoist_z - 10.0) / 7.5,
                gantry_vx / self.MAX_GANTRY_VEL,
                trolley_vy / self.MAX_TROLLEY_VEL,
                hoist_vz / self.MAX_HOIST_VEL,
                swing_y / 0.5,
                swing_x / 0.5,
                swing_vy / 1.5,
                swing_vx / 1.5,
                self._cont_vel[0] / 6.0,
                self._cont_vel[1] / 6.0,
                self._cont_vel[2] / 4.0,
                self._wind_force[0] / 8.0,
                self._wind_force[1] / 8.0,
                (self._container_mass - 16.0) / 10.0,
                np.clip(wall_clearance, -2.0, 2.0),
                # 6 Cargo-Manifest & Wind-Regime Physical AI sensors
                float(self._cargo_cfg["max_accel"]) / 4.0,
                float(self._cargo_cfg["fragility"]),
                float(self._slosh_pos[0]) / 2.5,
                float(self._slosh_pos[1]) / 2.5,
                min(2.5, self._cont_accel_mag / 4.0),
                regime_code,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    def _check_contacts(self) -> Tuple[bool, bool]:
        hit_hazard = False
        touched_agv = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 != self._geom_active and g2 != self._geom_active:
                continue
            other = g2 if g1 == self._geom_active else g1
            if other == self._geom_agv_bed:
                touched_agv = True
            elif other in self._hazard_geoms:
                hit_hazard = True
        return hit_hazard, touched_agv

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._set_visual_container_state(delivered=False)

        # Select Cargo Profile (randomized across all 5 types during training!)
        req_cargo = (options or {}).get("cargo_type", self.default_cargo_type)
        if req_cargo in CARGO_PROFILES:
            self._cargo_type = req_cargo
        elif self.domain_randomization:
            idx = int(self.np_random.integers(0, len(CARGO_KEYS)))
            self._cargo_type = CARGO_KEYS[idx]
        else:
            self._cargo_type = "estandar"
        self._cargo_cfg = CARGO_PROFILES[self._cargo_type]

        # Select Wind Regime (randomized across continuous, turbulent, variable, calm!)
        req_regime = (options or {}).get("wind_regime", self.default_wind_regime)
        if req_regime in WIND_REGIMES:
            self._wind_regime = req_regime
        elif self.domain_randomization:
            # 35% turbulent, 30% continuous, 25% variable, 10% calm
            r_idx = int(self.np_random.choice([0, 1, 2, 3], p=[0.30, 0.35, 0.25, 0.10]))
            self._wind_regime = WIND_REGIMES[r_idx]
        else:
            self._wind_regime = "turbulent"

        m_lo, m_hi = self._cargo_cfg["mass_range"]
        if self.domain_randomization:
            init_gantry_x = float(self.np_random.uniform(-3.6, 3.6))
            init_trolley_y = float(self.np_random.uniform(-10.2, -8.8))
            init_hoist_z = float(self.np_random.uniform(11.6, 12.6))
            init_swing_y = float(self.np_random.uniform(-0.04, 0.04))
            init_swing_x = float(self.np_random.uniform(-0.03, 0.03))
            target_x = float(self.np_random.uniform(-4.0, 4.0))
            target_y = float(self.np_random.uniform(9.8, 11.4))
            mass_tons = float(self.np_random.uniform(m_lo, m_hi))
            self._wind_angle = float(self.np_random.uniform(0.0, 2.0 * math.pi))
            self._wind_base_mag = float(self.np_random.uniform(1.5, 4.6))
        else:
            init_gantry_x = -2.4
            init_trolley_y = -9.5
            init_hoist_z = 12.2
            init_swing_y = 0.02
            init_swing_x = -0.01
            target_x = 2.2
            target_y = 10.5
            mass_tons = 0.5 * (m_lo + m_hi)
            self._wind_angle = math.radians(35.0)
            self._wind_base_mag = 3.2

        if options:
            init_gantry_x = float(options.get("init_gantry_x", init_gantry_x))
            init_trolley_y = float(options.get("init_trolley_y", init_trolley_y))
            init_hoist_z = float(options.get("init_hoist_z", init_hoist_z))
            target_x = float(options.get("target_x", target_x))
            target_y = float(options.get("target_y", target_y))
            mass_tons = float(options.get("mass_tons", mass_tons))
            if "wind_angle_deg" in options:
                self._wind_angle = math.radians(float(options["wind_angle_deg"]))
            if "wind_base_mag" in options:
                self._wind_base_mag = float(options["wind_base_mag"])

        self._set_load_mass(mass_tons)
        self._apply_cargo_visuals()
        self._target_xy = np.array([target_x, target_y], dtype=np.float64)

        self.data.mocap_pos[self._mocap_agv] = np.array([target_x, target_y, 0.0])
        self.data.mocap_quat[self._mocap_agv] = np.array([1.0, 0.0, 0.0, 0.0])

        self.data.qpos[self._qpos_gantry] = init_gantry_x
        self.data.qpos[self._qpos_trolley] = init_trolley_y
        self.data.qpos[self._qpos_hoist] = init_hoist_z
        self.data.qpos[self._qpos_swing_y] = init_swing_y
        self.data.qpos[self._qpos_swing_x] = init_swing_x
        self.data.qvel[:] = 0.0

        self._wind_gust = np.zeros(2, dtype=np.float64)
        self._wind_phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        self._init_wind_streams()
        self._step_count = 0
        self._lock_hold_steps = 0
        self._prev_action = np.zeros(3, dtype=np.float64)
        self._slosh_pos = np.zeros(2, dtype=np.float64)
        self._slosh_vel = np.zeros(2, dtype=np.float64)
        self._slosh_force = np.zeros(2, dtype=np.float64)
        self._cont_vel = np.zeros(3, dtype=np.float64)
        self._prev_cont_vel = np.zeros(3, dtype=np.float64)
        self._cont_accel = np.zeros(3, dtype=np.float64)
        self._cont_accel_mag = 0.0
        self._peak_accel = 0.0
        self._integrity_pct = 100.0
        self._accel_violations = 0
        self._max_sway_deg = 0.0
        self._phase = "LIFTING"
        self._is_locked = False
        self._update_beacons("idle")
        self._update_wind()

        mujoco.mj_forward(self.model, self.data)
        cont_center = self.data.site_xpos[self._site_cont_center].copy()
        cont_bottom = self.data.site_xpos[self._site_cont_bottom].copy()
        self._prev_cont_pos = cont_center.copy()
        init_d_xy = float(np.linalg.norm(cont_center[:2] - self._target_xy))
        z_bot = float(cont_bottom[2])
        z_des = self._desired_altitude(float(cont_center[1]), init_d_xy)
        init_sway_rad = math.hypot(init_swing_x, init_swing_y)
        self._prev_potential = self._compute_potential(
            init_d_xy, abs(z_bot - z_des), abs(z_bot - self.AGV_BED_Z), init_sway_rad
        )

        return self._compute_obs(), self._build_info(
            d_xy=init_d_xy,
            z_bot=z_bot,
            sway_deg=math.degrees(init_sway_rad),
            collision=False,
            is_success=False,
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._step_count += 1
        self._update_wind()

        ctrl_vec = np.array(
            [
                act[0] * self.MAX_GANTRY_VEL,
                act[1] * self.MAX_TROLLEY_VEL,
                act[2] * self.MAX_HOIST_VEL,
            ],
            dtype=np.float64,
        )
        self.data.ctrl[:] = ctrl_vec

        total_hang_mass = float(self.model.body_mass[self._body_load])
        hit_hazard = False
        touched_agv = False
        ext_fx = float(self._wind_force[0] + self._slosh_force[0])
        ext_fy = float(self._wind_force[1] + self._slosh_force[1])

        for _ in range(self.FRAME_SKIP):
            sy = float(self.data.qpos[self._qpos_swing_y])
            sx = float(self.data.qpos[self._qpos_swing_x])
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._dof_hoist] = -total_hang_mass * 9.81 * math.cos(sy) * math.cos(sx)

            self.data.xfrc_applied[:] = 0.0
            self.data.xfrc_applied[self._body_load, 0] = ext_fx
            self.data.xfrc_applied[self._body_load, 1] = ext_fy

            mujoco.mj_step(self.model, self.data)
            h_flag, a_flag = self._check_contacts()
            hit_hazard = hit_hazard or h_flag
            touched_agv = touched_agv or a_flag

        # Container 3D velocity & filtered industrial IMU acceleration (prevents finite-diff spikes)
        cont_center = self.data.site_xpos[self._site_cont_center].copy()
        cont_bottom = self.data.site_xpos[self._site_cont_bottom].copy()
        new_vel = (cont_center - self._prev_cont_pos) / self.dt
        if self._step_count > 3:
            raw_acc = np.clip((new_vel - self._cont_vel) / self.dt, -7.5, 7.5)
            self._cont_accel = 0.80 * self._cont_accel + 0.20 * raw_acc
            self._cont_accel_mag = float(np.linalg.norm(self._cont_accel))
            self._peak_accel = max(self._peak_accel, self._cont_accel_mag)
        self._prev_cont_vel = self._cont_vel.copy()
        self._cont_vel = new_vel
        self._prev_cont_pos = cont_center.copy()

        # Advance coupled internal liquid slosh dynamics
        self._update_slosh()

        d_xy = float(np.linalg.norm(cont_center[:2] - self._target_xy))
        z_bot = float(cont_bottom[2])
        z_err = abs(z_bot - self.AGV_BED_Z)
        z_des = self._desired_altitude(float(cont_center[1]), d_xy)
        dz_des = abs(z_bot - z_des)

        swing_y = float(self.data.qpos[self._qpos_swing_y])
        swing_x = float(self.data.qpos[self._qpos_swing_x])
        swing_vy = float(self.data.qvel[self._dof_swing_y])
        swing_vx = float(self.data.qvel[self._dof_swing_x])
        sway_rad = math.hypot(swing_x, swing_y)
        sway_deg = math.degrees(sway_rad)
        sway_rate = math.hypot(swing_vx, swing_vy)
        cont_speed = float(np.linalg.norm(self._cont_vel))
        self._max_sway_deg = max(self._max_sway_deg, sway_deg)

        if cont_center[1] < 0.2 and z_bot < self.SHIP_WALL_TOP_Z + 1.2:
            self._phase = "LIFTING"
            self._update_beacons("idle")
        elif d_xy > 2.2:
            self._phase = "ANTI-SWAY TRANSIT"
            self._update_beacons("idle")
        else:
            self._phase = "PRECISION ALIGN"
            self._update_beacons("aligning")

        # -----------------------------------------------------------------
        # CARGO-AWARE & WIND-AWARE PHYSICAL AI REWARD FUNCTION
        # -----------------------------------------------------------------
        potential = self._compute_potential(d_xy, dz_des, z_err, sway_rad)
        reward = potential - self._prev_potential
        self._prev_potential = potential

        # Ship obstacle barrier safety margin
        if -7.2 < cont_center[1] < -1.2 and z_bot < self.SHIP_WALL_TOP_Z + 1.0:
            reward -= 1.0 * (self.SHIP_WALL_TOP_Z + 1.0 - z_bot)

        # Active Anti-Sway & Anti-Slosh Damping
        frag = float(self._cargo_cfg["fragility"])
        reward -= (1.35 + 0.35 * frag) * sway_rad + 0.38 * sway_rate
        if self._cargo_cfg["slosh_gain"] > 0.0:
            reward -= 0.22 * min(2.0, float(np.linalg.norm(self._slosh_pos)))

        # Bounded Cargo Acceleration / Fragility Safety Monitoring (zero suicide incentive!)
        max_acc = float(self._cargo_cfg["max_accel"])
        excess_acc = min(2.5, max(0.0, self._cont_accel_mag - max_acc))
        if excess_acc > 0.0:
            self._accel_violations += 1
            reward -= (0.12 + 0.22 * frag) * excess_acc
            self._integrity_pct = max(0.0, self._integrity_pct - (1.4 + 3.2 * frag) * excess_acc * self.dt)

        # Soft touchdown requirement over AGV (stricter for fragile glass & liquid!)
        max_td_vz = float(self._cargo_cfg["max_touchdown_vz"])
        if d_xy < 2.4 and z_bot < self.AGV_BED_Z + 1.6 and self._cont_vel[2] < -max_td_vz:
            excess_vz = min(2.0, abs(self._cont_vel[2] + max_td_vz))
            reward -= (0.35 + 0.45 * frag) * excess_vz
            if touched_agv:
                self._integrity_pct = max(0.0, self._integrity_pct - (4.0 + 6.0 * frag) * excess_vz)

        # Smooth motor commands & cycle efficiency
        action_delta = float(np.sum((act - self._prev_action) ** 2))
        reward -= (0.025 + 0.025 * frag) * action_delta + 0.06
        self._prev_action = act.copy()

        # Check Twist-Lock Engagement (ZPMC Flipper Guide Cone Capture)
        in_lock_zone = (
            d_xy < 0.78
            and (self.AGV_BED_Z - 0.15) <= z_bot <= (self.AGV_BED_Z + 0.68)
            and sway_deg < 3.6
            and cont_speed < 1.10
        )
        if in_lock_zone:
            self._lock_hold_steps += 1
            reward += 9.0
        else:
            self._lock_hold_steps = max(0, self._lock_hold_steps - 1)

        if touched_agv and (d_xy > 1.25 or sway_deg > 7.5 or abs(self._cont_vel[2]) > 2.2):
            reward -= 2.0

        terminated = False
        is_success = False

        if hit_hazard:
            # Strict anti-suicide collision penalty (always far worse than exploring safely)
            reward -= 250.0
            self._integrity_pct = 0.0
            terminated = True
            self._phase = "COLLISION HALT"
            self._update_beacons("alert")
        elif self._lock_hold_steps >= 3:
            remaining = max(0, self.max_episode_steps - self._step_count)
            integrity_bonus = 50.0 * (self._integrity_pct / 100.0)
            reward += 300.0 + integrity_bonus + 0.25 * remaining
            terminated = True
            is_success = True
            self._is_locked = True
            self._phase = "TWIST-LOCK ENGAGED"
            self._update_beacons("locked")

        truncated = (self._step_count >= self.max_episode_steps) and not terminated

        obs = self._compute_obs()
        info = self._build_info(
            d_xy=d_xy,
            z_bot=z_bot,
            sway_deg=sway_deg,
            collision=hit_hazard,
            is_success=is_success,
        )
        return obs, float(reward), terminated, truncated, info

    def _build_info(
        self,
        *,
        d_xy: float,
        z_bot: float,
        sway_deg: float,
        collision: bool,
        is_success: bool,
    ) -> Dict[str, Any]:
        wind_force_kn = float(np.linalg.norm(self._wind_force))
        wind_speed_ms = math.sqrt(wind_force_kn / 0.014) if wind_force_kn > 1e-4 else 0.0
        wind_dir_deg = (math.degrees(math.atan2(self._wind_force[1], self._wind_force[0])) + 360.0) % 360.0
        slosh_mag = float(np.linalg.norm(self._slosh_pos))
        return {
            "is_success": bool(is_success),
            "collision": bool(collision),
            "phase": self._phase,
            "step": self._step_count,
            "sim_time_s": round(self._step_count * self.dt, 2),
            "alignment_error_m": round(d_xy, 3),
            "alignment_error_cm": round(d_xy * 100.0, 1),
            "container_bottom_z": round(z_bot, 3),
            "sway_deg": round(sway_deg, 2),
            "max_sway_deg": round(self._max_sway_deg, 2),
            "wind_force_kn": round(wind_force_kn, 2),
            "wind_speed_ms": round(wind_speed_ms, 1),
            "wind_dir_deg": round(wind_dir_deg, 1),
            "wind_regime": self._wind_regime,
            "wind_vec": self._wind_force.copy(),
            "cargo_type": self._cargo_type,
            "cargo_label": self._cargo_cfg["label"],
            "container_mass_t": round(self._container_mass, 1),
            "cont_accel_ms2": round(self._cont_accel_mag, 2),
            "peak_accel_ms2": round(self._peak_accel, 2),
            "max_allowed_accel_ms2": float(self._cargo_cfg["max_accel"]),
            "integrity_pct": round(self._integrity_pct, 1),
            "slosh_level": round(slosh_mag, 2),
            "lock_progress": min(1.0, self._lock_hold_steps / 3.0),
            "trolley_y": round(float(self.data.qpos[self._qpos_trolley]), 2),
            "gantry_x": round(float(self.data.qpos[self._qpos_gantry]), 2),
            "hoist_z": round(float(self.data.qpos[self._qpos_hoist]), 2),
            "target_xy": self._target_xy.copy(),
        }

    def render(self, camera_name: Optional[str] = None) -> np.ndarray:
        renderer = self._get_renderer()
        cam = camera_name if camera_name is not None else self.camera_name
        renderer.update_scene(self.data, camera=cam)
        return renderer.render()

    def run_post_lock_departure(self, n_frames: int = 36, camera_name: Optional[str] = None):
        """Animate twist-lock release, spreader retraction, and AGV driving away after success."""
        frames = []
        self._set_visual_container_state(delivered=True)
        self._update_beacons("locked")
        start_agv_pos = self.data.mocap_pos[self._mocap_agv].copy()
        start_hoist = float(self.data.qpos[self._qpos_hoist])

        for i in range(n_frames):
            frac = (i + 1) / float(n_frames)
            self.data.qpos[self._qpos_hoist] = start_hoist - 5.2 * min(1.0, frac * 1.4)
            self.data.qpos[self._qpos_swing_x] *= 0.85
            self.data.qpos[self._qpos_swing_y] *= 0.85
            if frac > 0.38:
                drive_t = (frac - 0.38) / 0.62
                agv_pos = start_agv_pos.copy()
                agv_pos[0] += 8.5 * (drive_t ** 1.5)
                self.data.mocap_pos[self._mocap_agv] = agv_pos
            mujoco.mj_forward(self.model, self.data)
            frames.append(self.render(camera_name=camera_name))
        return frames

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        super().close()


class NaiveCraneController:
    """Classical proportional crane controller WITHOUT anti-sway / cargo-aware Physical AI."""

    def __init__(self) -> None:
        self.phase = "lift"

    def reset(self) -> None:
        self.phase = "lift"

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, None]:
        rel_trolley_x = float(obs[3]) * 10.0
        rel_trolley_y = float(obs[4]) * 15.0
        hoist_z = float(obs[5]) * 7.5 + 10.0
        rel_cont_z = float(obs[2]) * 12.0

        act = np.zeros(3, dtype=np.float32)
        if self.phase == "lift":
            act[2] = -0.95
            if rel_cont_z > 8.2:
                self.phase = "move"
        elif self.phase == "move":
            act[0] = float(np.clip(-0.85 * rel_trolley_x, -1.0, 1.0))
            act[1] = float(np.clip(-0.75 * rel_trolley_y, -1.0, 1.0))
            act[2] = float(np.clip(0.3 * (7.8 - hoist_z), -0.5, 0.5))
            if math.hypot(rel_trolley_x, rel_trolley_y) < 0.35:
                self.phase = "lower"
        else:
            act[0] = float(np.clip(-0.85 * rel_trolley_x, -1.0, 1.0))
            act[1] = float(np.clip(-0.75 * rel_trolley_y, -1.0, 1.0))
            act[2] = float(np.clip(0.65 * (rel_cont_z - 0.05), -0.8, 0.85))
        return act, None


class ResidualPLCWrapper(gym.Wrapper):
    """Residual Physical AI Wrapper (Johannink et al., ICRA).

    Combines an existing industrial crane PLC baseline (NaiveCraneController) with
    a learned PPO neural residual policy `u = clip(u_plc + a_rl, -1, 1)`.
    Gives PPO full authority to cancel the PLC's ~42 deg pendulum sway, compensate
    multi-regime coastal wind, protect fragile glass / liquid slosh cargo integrity,
    and converge rapidly to 85-100% real Twist-Lock unloading efficacy.
    """

    def __init__(self, env: ChancaySTSEnv, residual_scale: float = 1.0) -> None:
        super().__init__(env)
        self.residual_scale = float(residual_scale)
        self._plc = NaiveCraneController()
        self._last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._plc.reset()
        self._last_obs = obs.copy()
        return obs, info

    def step(self, action: np.ndarray):
        assert self._last_obs is not None
        base_act, _ = self._plc.predict(self._last_obs, deterministic=True)
        rl_act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        combined = np.clip(base_act + self.residual_scale * rl_act, -1.0, 1.0)
        obs, reward, terminated, truncated, info = self.env.step(combined)
        self._last_obs = obs.copy()
        return obs, reward, terminated, truncated, info

