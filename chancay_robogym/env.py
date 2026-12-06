"""Gymnasium Physical AI Environment: Megapuerto de Chancay Automated STS Crane.

Replicates an automated ZPMC Ship-to-Shore (STS) gantry crane unloading 20-ft
containers from a berthed vessel onto an autonomous electric terminal truck
(DCV/AGV) under dynamic Peruvian Pacific coastal wind gusts.

Physics highlights:
- 3 actuated industrial DOFs: gantry rail travel (X), boom trolley (Y), hoist winch (Z)
- 2 passive underactuated spherical pendulum DOFs with variable-length Coriolis coupling
- Real-time Ornstein-Uhlenbeck coastal wind turbulence applied to the suspended load
- Domain randomization: container mass (10-26 t), target AGV bay position, initial sway
- Safety collision checking against ship container obstacle stacks and quay apron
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


class ChancaySTSEnv(gym.Env):
    """Megapuerto de Chancay Automated STS Gantry Crane RL Environment."""

    metadata = {
        "render_modes": ["rgb_array"],
        "render_fps": 20,
    }

    # Physical constants matching chancay_sts.xml
    AGV_BED_Z: float = 1.65
    SHIP_WALL_TOP_Z: float = 7.20
    SAFE_TRANSIT_Z: float = 9.80
    MAX_GANTRY_VEL: float = 3.5
    MAX_TROLLEY_VEL: float = 5.5
    MAX_HOIST_VEL: float = 3.5
    FRAME_SKIP: int = 10  # 10 * 0.005s = 0.05s control period (20 Hz)

    def __init__(
        self,
        render_mode: Optional[str] = None,
        camera_name: str = "hero_port",
        render_width: int = 960,
        render_height: int = 540,
        wind_strength: float = 1.0,
        domain_randomization: bool = True,
        max_episode_steps: int = 450,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.render_width = render_width
        self.render_height = render_height
        self.wind_strength = float(wind_strength)
        self.domain_randomization = bool(domain_randomization)
        self.max_episode_steps = int(max_episode_steps)

        # Load MuJoCo model & data
        self.model = mujoco.MjModel.from_xml_path(str(ASSET_XML))
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs for zero-overhead stepping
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

        # Identify hazardous obstacle geoms (everything collision-enabled except active container & AGV bed)
        self._hazard_geoms = set()
        for gid in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name.startswith("ship_obs_") or name in ("ship_deck_col", "quay_col"):
                self._hazard_geoms.add(gid)

        # Save nominal mass/inertia of spreader_load for domain randomization
        self._nominal_body_mass = float(self.model.body_mass[self._body_load])
        self._nominal_body_inertia = self.model.body_inertia[self._body_load].copy()
        self._spreader_tare_mass = 4.72  # Spreader + flippers + stripes (tons)
        self._container_mass = 16.0

        # Spaces: 3D velocity commands, 20D physical sensor observation
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(20,), dtype=np.float32)

        # Episode runtime state
        self._step_count = 0
        self._lock_hold_steps = 0
        self._target_xy = np.array([0.0, 10.5], dtype=np.float64)
        self._wind_base = np.zeros(2, dtype=np.float64)
        self._wind_gust = np.zeros(2, dtype=np.float64)
        self._wind_force = np.zeros(2, dtype=np.float64)
        self._wind_phase = 0.0
        self._prev_action = np.zeros(3, dtype=np.float64)
        self._prev_potential = 0.0
        self._prev_cont_pos = np.zeros(3, dtype=np.float64)
        self._cont_vel = np.zeros(3, dtype=np.float64)
        self._max_sway_deg = 0.0
        self._phase = "LIFTING"
        self._is_locked = False

        # Lazy-initialized offscreen renderer (avoids GL context issues in headless workers)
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
        """Apply randomized container mass while keeping inertial scaling consistent."""
        self._container_mass = float(container_mass_tons)
        total_mass = self._spreader_tare_mass + self._container_mass
        scale = total_mass / self._nominal_body_mass
        self.model.body_mass[self._body_load] = total_mass
        self.model.body_inertia[self._body_load] = self._nominal_body_inertia * scale
        mujoco.mj_setConst(self.model, self.data)

    def _set_visual_container_state(self, delivered: bool) -> None:
        """Toggle suspended container visibility vs AGV-mounted container for release animation."""
        active_alpha = 0.0 if delivered else 1.0
        delivered_alpha = 1.0 if delivered else 0.0
        self.model.geom_rgba[self._geom_active, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_s1, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_s2, 3] = active_alpha
        self.model.geom_rgba[self._geom_active_rm, 3] = active_alpha
        self.model.geom_rgba[self._geom_delivered, 3] = delivered_alpha

    def _update_beacons(self, mode: str) -> None:
        """Update AGV twist-lock status lights: 'idle', 'aligning', 'locked', or 'alert'."""
        if mode == "locked":
            beacon_rgba = np.array([0.06, 0.98, 0.42, 1.0])
            pad_rgba = np.array([0.08, 0.96, 0.45, 0.78])
        elif mode == "aligning":
            beacon_rgba = np.array([0.05, 0.90, 1.00, 1.0])
            pad_rgba = np.array([0.98, 0.80, 0.10, 0.72])
        elif mode == "alert":
            beacon_rgba = np.array([0.98, 0.16, 0.12, 1.0])
            pad_rgba = np.array([0.95, 0.18, 0.12, 0.72])
        else:
            beacon_rgba = np.array([0.98, 0.65, 0.05, 1.0])
            pad_rgba = np.array([0.02, 0.85, 0.95, 0.55])

        for gid in self._geom_beacons:
            self.model.geom_rgba[gid] = beacon_rgba
        self.model.geom_rgba[self._geom_target_pad] = pad_rgba

    def _update_wind(self, rng: Optional[np.random.Generator] = None) -> None:
        """Advance realistic Peruvian Pacific coastal wind (Ornstein-Uhlenbeck + wave gusts)."""
        if self.wind_strength <= 0.0:
            self._wind_force[:] = 0.0
            self._update_wind_indicator()
            return

        gen = rng if rng is not None else self.np_random
        theta_ou = 0.55
        sigma_ou = 1.85 * self.wind_strength
        noise = gen.normal(0.0, 1.0, size=2)
        self._wind_gust += -theta_ou * self._wind_gust * self.dt + sigma_ou * math.sqrt(self.dt) * noise
        t = self._step_count * self.dt
        gust_wave = 1.45 * self.wind_strength * np.array([
            math.sin(0.65 * t + self._wind_phase),
            math.cos(0.48 * t + 0.7 * self._wind_phase),
        ])
        self._wind_force = np.clip(self._wind_base + self._wind_gust + gust_wave, -7.8, 7.8)
        self._update_wind_indicator()

    def _update_wind_indicator(self) -> None:
        """Orient the 3D wind vector arrow in the scene to match real-time wind."""
        mag = float(np.linalg.norm(self._wind_force))
        yaw = math.atan2(self._wind_force[1], self._wind_force[0]) if mag > 1e-3 else 0.0
        half_yaw = 0.5 * yaw
        self.data.mocap_pos[self._mocap_wind] = np.array([-10.5, 3.5, 14.5])
        self.data.mocap_quat[self._mocap_wind] = np.array([math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)])
        # Scale visual shaft slightly by wind speed
        arrow_len = max(0.35, min(3.4, 0.45 * mag))
        self.model.geom_size[self._geom_wind_shaft, 1] = arrow_len * 0.5
        self.model.geom_pos[self._geom_wind_shaft, 0] = arrow_len * 0.5
        self.model.geom_pos[self._geom_wind_tip, 0] = arrow_len + 0.18

    def _compute_potential(self, d_xy: float, dz_des: float, z_err: float, sway_rad: float) -> float:
        """Potential-Based Reward Shaping (Ng et al. 1999) — strictly zero gain for hovering."""
        align_well = 48.0 * math.exp(-1.15 * d_xy) * math.exp(-0.75 * z_err) * math.exp(-4.0 * sway_rad)
        return -3.4 * d_xy - 2.1 * dz_des + align_well

    def _desired_altitude(self, cont_y: float, d_xy: float) -> float:
        """Compute collision-safe altitude profile clearing the 7.2m ship-edge obstacle wall."""
        if cont_y < 0.2:
            # Over ship deck and quay-side container wall -> hoist safely above 7.2m wall
            return self.SAFE_TRANSIT_Z
        if d_xy > 2.4:
            # Smooth approach descent over quay apron
            frac = np.clip((d_xy - 2.4) / 8.0, 0.0, 1.0)
            return self.AGV_BED_Z + 2.8 + frac * (self.SAFE_TRANSIT_Z - (self.AGV_BED_Z + 2.8))
        # Final vertical descent onto AGV twist-lock pins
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
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    def _check_contacts(self) -> Tuple[bool, bool]:
        """Inspect MuJoCo contacts: returns (hit_hazard, touched_agv_bed)."""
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

        # Sample realistic Chancay operational conditions
        if self.domain_randomization:
            init_gantry_x = float(self.np_random.uniform(-3.8, 3.8))
            init_trolley_y = float(self.np_random.uniform(-10.2, -8.8))
            init_hoist_z = float(self.np_random.uniform(11.6, 12.6))
            init_swing_y = float(self.np_random.uniform(-0.04, 0.04))
            init_swing_x = float(self.np_random.uniform(-0.03, 0.03))
            target_x = float(self.np_random.uniform(-4.2, 4.2))
            target_y = float(self.np_random.uniform(9.8, 11.4))
            mass_tons = float(self.np_random.uniform(10.0, 26.0))
        else:
            init_gantry_x = -2.2
            init_trolley_y = -9.5
            init_hoist_z = 12.2
            init_swing_y = 0.02
            init_swing_x = -0.01
            target_x = 2.4
            target_y = 10.5
            mass_tons = 18.0

        # Allow deterministic scenario overrides via options (useful for side-by-side demos!)
        if options:
            init_gantry_x = float(options.get("init_gantry_x", init_gantry_x))
            init_trolley_y = float(options.get("init_trolley_y", init_trolley_y))
            init_hoist_z = float(options.get("init_hoist_z", init_hoist_z))
            target_x = float(options.get("target_x", target_x))
            target_y = float(options.get("target_y", target_y))
            mass_tons = float(options.get("mass_tons", mass_tons))

        self._set_load_mass(mass_tons)
        self._target_xy = np.array([target_x, target_y], dtype=np.float64)

        # Place Autonomous Electric Truck (AGV/DCV) at target quay bay
        self.data.mocap_pos[self._mocap_agv] = np.array([target_x, target_y, 0.0])
        self.data.mocap_quat[self._mocap_agv] = np.array([1.0, 0.0, 0.0, 0.0])

        # Initialize crane joints (container just lifted off ship bay stack)
        self.data.qpos[self._qpos_gantry] = init_gantry_x
        self.data.qpos[self._qpos_trolley] = init_trolley_y
        self.data.qpos[self._qpos_hoist] = init_hoist_z
        self.data.qpos[self._qpos_swing_y] = init_swing_y
        self.data.qpos[self._qpos_swing_x] = init_swing_x
        self.data.qvel[:] = 0.0

        # Sample coastal wind baseline
        wind_angle = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        wind_base_mag = float(self.np_random.uniform(1.2, 4.2)) * self.wind_strength
        self._wind_base = wind_base_mag * np.array([math.cos(wind_angle), math.sin(wind_angle)])
        self._wind_gust = np.zeros(2, dtype=np.float64)
        self._wind_phase = float(self.np_random.uniform(0.0, 2.0 * math.pi))
        self._step_count = 0
        self._lock_hold_steps = 0
        self._prev_action = np.zeros(3, dtype=np.float64)
        self._max_sway_deg = 0.0
        self._phase = "LIFTING"
        self._is_locked = False
        self._update_beacons("idle")
        self._update_wind()

        mujoco.mj_forward(self.model, self.data)
        cont_center = self.data.site_xpos[self._site_cont_center].copy()
        cont_bottom = self.data.site_xpos[self._site_cont_bottom].copy()
        self._prev_cont_pos = cont_center.copy()
        self._cont_vel = np.zeros(3, dtype=np.float64)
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

        # Velocity setpoints for the 3 industrial motors
        ctrl_vec = np.array(
            [
                act[0] * self.MAX_GANTRY_VEL,
                act[1] * self.MAX_TROLLEY_VEL,
                act[2] * self.MAX_HOIST_VEL,
            ],
            dtype=np.float64,
        )
        self.data.ctrl[:] = ctrl_vec

        # Sub-step RK4 physics with exact electromagnetic winch brake & live coastal wind
        total_hang_mass = float(self.model.body_mass[self._body_load])
        hit_hazard = False
        touched_agv = False

        for _ in range(self.FRAME_SKIP):
            # Exact gravity compensation on hoist winch (zero static cable sag, preserves pendulum coupling)
            sy = float(self.data.qpos[self._qpos_swing_y])
            sx = float(self.data.qpos[self._qpos_swing_x])
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._dof_hoist] = -total_hang_mass * 9.81 * math.cos(sy) * math.cos(sx)

            # Live coastal wind aerodynamic drag applied to the suspended load body
            self.data.xfrc_applied[:] = 0.0
            self.data.xfrc_applied[self._body_load, 0] = self._wind_force[0]
            self.data.xfrc_applied[self._body_load, 1] = self._wind_force[1]

            mujoco.mj_step(self.model, self.data)
            h_flag, a_flag = self._check_contacts()
            hit_hazard = hit_hazard or h_flag
            touched_agv = touched_agv or a_flag

        # Compute container kinematics
        cont_center = self.data.site_xpos[self._site_cont_center].copy()
        cont_bottom = self.data.site_xpos[self._site_cont_bottom].copy()
        self._cont_vel = (cont_center - self._prev_cont_pos) / self.dt
        self._prev_cont_pos = cont_center.copy()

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

        # Determine operational phase for telemetry & visual beacons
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
        # PHYSICAL AI REWARD FUNCTION (Anti-Hovering PBRS + Safety + Speed)
        # -----------------------------------------------------------------
        potential = self._compute_potential(d_xy, dz_des, z_err, sway_rad)
        reward = potential - self._prev_potential
        self._prev_potential = potential

        # Extra barrier safety margin near the 7.2m ship obstacle stack
        if -7.2 < cont_center[1] < -1.2 and z_bot < self.SHIP_WALL_TOP_Z + 1.0:
            reward -= 1.0 * (self.SHIP_WALL_TOP_Z + 1.0 - z_bot)

        # Active Anti-Sway Damping (key Physical AI objective!)
        reward -= 1.5 * sway_rad + 0.45 * sway_rate

        # Discourage slamming downward when close to AGV flatbed
        if d_xy < 2.4 and z_bot < self.AGV_BED_Z + 1.5 and self._cont_vel[2] < -0.75:
            reward -= 0.8 * abs(self._cont_vel[2] + 0.75)

        # Smooth industrial motor profiles & cycle-time efficiency (strictly negative if hovering!)
        action_delta = float(np.sum((act - self._prev_action) ** 2))
        reward -= 0.03 * action_delta + 0.12
        self._prev_action = act.copy()

        # Check Twist-Lock Engagement (ZPMC Flipper Guide Cone Capture -> Success!)
        in_lock_zone = (
            d_xy < 0.75
            and (self.AGV_BED_Z - 0.15) <= z_bot <= (self.AGV_BED_Z + 0.65)
            and sway_deg < 3.5
            and cont_speed < 1.05
        )
        if in_lock_zone:
            self._lock_hold_steps += 1
            reward += 8.0  # strong incentive to hold steady until twist-lock pins engage
        else:
            self._lock_hold_steps = max(0, self._lock_hold_steps - 1)

        # Penalize only truly reckless slams outside the AGV capture zone
        if touched_agv and (d_xy > 1.25 or sway_deg > 7.5 or abs(self._cont_vel[2]) > 2.2):
            reward -= 2.5

        terminated = False
        is_success = False

        if hit_hazard:
            reward -= 35.0
            terminated = True
            self._phase = "COLLISION HALT"
            self._update_beacons("alert")
        elif self._lock_hold_steps >= 3:
            remaining = max(0, self.max_episode_steps - self._step_count)
            reward += 280.0 + 0.30 * remaining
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
        # Convert aerodynamic drag force back to equivalent coastal wind speed (m/s)
        wind_speed_ms = math.sqrt(wind_force_kn / 0.014) if wind_force_kn > 1e-4 else 0.0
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
            "wind_vec": self._wind_force.copy(),
            "container_mass_t": round(self._container_mass, 1),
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
            # Retract empty yellow spreader smoothly upward
            self.data.qpos[self._qpos_hoist] = start_hoist - 5.2 * min(1.0, frac * 1.4)
            self.data.qpos[self._qpos_swing_x] *= 0.85
            self.data.qpos[self._qpos_swing_y] *= 0.85
            # Once spreader clears container roof, AGV drives smoothly down the Chancay quay lane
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
    """Classical naive proportional crane controller WITHOUT anti-sway physics AI.

    Used as a realistic baseline to demonstrate why Physical AI (RL) outperforms
    conventional open-loop/proportional automation under pendulum sway and coastal wind.
    """

    def __init__(self) -> None:
        self.phase = "lift"

    def reset(self) -> None:
        self.phase = "lift"

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, None]:
        # Unpack normalized observations
        rel_trolley_x = float(obs[3]) * 10.0
        rel_trolley_y = float(obs[4]) * 15.0
        hoist_z = float(obs[5]) * 7.5 + 10.0
        rel_cont_z = float(obs[2]) * 12.0  # height above AGV bed (1.65m)

        # Simple 3-stage state machine: lift -> drive fast -> lower (ignores pendulum swing!)
        act = np.zeros(3, dtype=np.float32)
        if self.phase == "lift":
            act[2] = -0.95  # hoist up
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
