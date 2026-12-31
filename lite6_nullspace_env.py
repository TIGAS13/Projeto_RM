import gymnasium as gym
from gymnasium import spaces
import numpy as np
from lite6_kinematics import (
    Q_MIN, Q_MAX, Q_MID, Q_REF,
    arm_segments,
    forward_kinematics_chain,
    position_jacobian,
    damped_pinv_and_nullspace,
    limit_nullspace_velocity,
    min_arm_obstacle_clearance,
    segment_point_distance,
    build_obs,
)


class Lite6NullSpaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dt: float = 0.02, episode_steps: int = 200):
        super().__init__()
        self.dt = dt
        self.max_steps = episode_steps
        self.v_max = 1.2
        self.safe_margin = 0.08   # zona onde começa a incentivar o desvio [m]
        self.shaping_cap = 0.10   # teto do potencial de distância [m]

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        # Postura inicial variada em torno de Q_REF
        self.q = Q_REF + np.array([
            self.np_random.uniform(-0.20, 0.20),
            self.np_random.uniform(-0.08, 0.08),
            self.np_random.uniform(-0.08, 0.08),
            self.np_random.uniform(-0.30, 0.30),
            self.np_random.uniform(-0.20, 0.20),
            self.np_random.uniform(-0.15, 0.15),
        ])
        self.q = np.clip(self.q, Q_MIN + 0.15, Q_MAX - 0.15)
        self.prev_dq = np.zeros(6, dtype=np.float64)

        pts = forward_kinematics_chain(self.q)
        self.x_start = pts[-1].copy()

        # Trajetória linear nos dois sentidos (+Y e -Y)
        total_time = self.max_steps * self.dt
        dir_y = 1.0 if self.np_random.random() < 0.5 else -1.0
        delta_x = np.array([
            self.np_random.uniform(-0.03, 0.03),
            dir_y * self.np_random.uniform(0.16, 0.22),
            self.np_random.uniform(-0.025, 0.025),
        ])
        self.xd_vel = delta_x / total_time

        # Respiração em 50% dos episódios (0 a 12 mm na vertical)
        if options is not None and "breathing" in options:
            self.breath_amp = float(options["breathing"])
        elif self.np_random.random() < 0.5:
            self.breath_amp = float(self.np_random.uniform(0.006, 0.012))
        else:
            self.breath_amp = 0.0
        self.breath_freq = float(self.np_random.uniform(0.20, 0.30))
        self.breath_phase = float(self.np_random.uniform(0.0, 2.0 * np.pi))

        if options is not None and "obs_center" in options:
            self.obs_center_base = np.array(options["obs_center"], dtype=np.float64)
            self.obs_radius = float(options.get("obs_radius", 0.065))
        else:
            # Raio efetivo realista e resolvível sem ferramenta (5.5 a 7.5 cm)
            self.obs_radius = float(self.np_random.uniform(0.055, 0.075))
            x_end = self.x_start + delta_x
            found = False
            for _ in range(300):
                q_future = self.q.copy()
                q_future[0] += dir_y * self.np_random.uniform(0.20, 0.55)
                segs_f = arm_segments(q_future)
                # Foca Cotovelo-L (1), Antebraço (2) e Punho (3) onde o espaço nulo tem alavanca
                seg_idx = int(self.np_random.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
                a, b = segs_f[seg_idx]
                on_arm = a + self.np_random.uniform(0.15, 0.90) * (b - a)

                # Coloca o centro de forma a criar penetração nominal entre -10 mm e +30 mm
                u = self.np_random.normal(size=3)
                u_norm = float(np.linalg.norm(u))
                if u_norm < 1e-6:
                    continue
                u /= u_norm
                penetration = float(self.np_random.uniform(-0.010, 0.030))
                candidate = on_arm + (self.obs_radius - penetration) * u

                start_ok = min_arm_obstacle_clearance(self.q, candidate, self.obs_radius) >= 0.030
                path_ok = segment_point_distance(self.x_start, x_end, candidate) - self.obs_radius >= 0.050
                above_table = candidate[2] >= 0.08
                if start_ok and path_ok and above_table:
                    self.obs_center_base = candidate
                    found = True
                    break
            if not found:
                segs0 = arm_segments(self.q)
                self.obs_center_base = segs0[2][0] + np.array([0.02, dir_y * 0.14, 0.05])

        self.obs_center = self._obstacle_at(0.0)
        self.prev_clearance = min_arm_obstacle_clearance(self.q, self.obs_center, self.obs_radius)
        return self._get_obs(), {}

    def _obstacle_at(self, t: float) -> np.ndarray:
        if self.breath_amp == 0.0:
            return self.obs_center_base.copy()
        dz = self.breath_amp * np.sin(2.0 * np.pi * self.breath_freq * t + self.breath_phase)
        return self.obs_center_base + np.array([0.0, 0.0, dz])

    def _get_obs(self) -> np.ndarray:
        return build_obs(self.q, self.xd_vel, self.obs_center, self.obs_radius)

    def step(self, action: np.ndarray):
        self.step_count += 1
        t = self.step_count * self.dt
        self.obs_center = self._obstacle_at(t)
        x_des = self.x_start + self.xd_vel * t

        x_cur = forward_kinematics_chain(self.q)[-1]
        J = position_jacobian(self.q)
        J_pinv, N = damped_pinv_and_nullspace(J)

        kp_task = 15.0
        dq_task = J_pinv @ (self.xd_vel + kp_task * (x_des - x_cur))

        dq_null_raw = np.clip(action, -1.0, 1.0) * self.v_max
        dq_null = limit_nullspace_velocity(self.q, dq_task, N @ dq_null_raw, self.dt)
        dq = dq_task + dq_null

        self.q = self.q + dq * self.dt

        clearance = min_arm_obstacle_clearance(self.q, self.obs_center, self.obs_radius)
        manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
        joint_limit_pen = float(np.sum(((self.q - Q_MID) / (Q_MAX - Q_MIN)) ** 2))
        q5_excess = max(abs(float(self.q[4])) - np.deg2rad(85.0), 0.0)
        q5_pen = q5_excess ** 2
        smooth_pen = float(np.sum((dq - self.prev_dq) ** 2))
        null_pen = float(np.sum(dq_null ** 2))
        self.prev_dq = dq.copy()

        # 1. Recompensa de sobrevivência sempre positiva (nunca compensa bater)
        clear_frac = float(np.clip(clearance / self.safe_margin, 0.0, 1.0))
        survival_rew = 0.2 + 0.8 * clear_frac

        # 2. Potential-based shaping: recompensa imediata por aumentar a folga perto do obstáculo
        phi_now = min(clearance, self.shaping_cap)
        phi_prev = min(self.prev_clearance, self.shaping_cap)
        shaping_rew = 40.0 * (0.99 * phi_now - phi_prev)
        self.prev_clearance = clearance

        reward = (
            survival_rew
            + shaping_rew
            + 0.15 * manip
            - 0.10 * joint_limit_pen
            - 0.50 * q5_pen
            - 0.01 * smooth_pen
            - 0.01 * null_pen
        )
        terminated = False

        if clearance < 0.0:
            reward = -50.0
            terminated = True

        if np.any(self.q < Q_MIN) or np.any(self.q > Q_MAX):
            reward -= 20.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        info = {"clearance": clearance, "task_error": float(np.linalg.norm(x_des - x_cur))}
        return self._get_obs(), float(reward), terminated, truncated, info