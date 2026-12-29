import gymnasium as gym
from gymnasium import spaces
import numpy as np
from lite6_kinematics import (
    Q_MIN, Q_MAX, Q_MID, Q_REF,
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
        self.v_max = 1.2  # velocidade máxima de exploração no espaço nulo [rad/s]
        self.safe_margin = 0.06  # margem de segurança à volta do copo [m]

        # Ação: 6 velocidades articulares normalizadas [-1, 1] projetadas em N(q)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # Observação (23 floats, ver build_obs em lite6_kinematics.py):
        # q (6) + pos_ee (3) + dir_vel_desejada (3) + pos_cotovelo (3) + rel_obs_cotovelo (3)
        # + rel_obs_ponto_mais_proximo (3) + dist_min (1) + manip (1)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(23,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0

        # Postura inicial confortável com cotovelo fletido
        self.q = Q_REF + self.np_random.uniform(-0.08, 0.08, size=6)
        self.prev_dq = np.zeros(6, dtype=np.float64)

        pts = forward_kinematics_chain(self.q)
        self.x_start = pts[-1].copy()

        # Trajetória médica linear de 20 cm ao longo da duração do episódio
        total_time = self.max_steps * self.dt
        delta_x = np.array([
            self.np_random.uniform(-0.04, 0.04),
            self.np_random.uniform(0.16, 0.22),
            self.np_random.uniform(-0.03, 0.03),
        ])
        self.xd_vel = delta_x / total_time

        if options is not None and "obs_center" in options:
            self.obs_center = np.array(options["obs_center"], dtype=np.float64)
            self.obs_radius = float(options.get("obs_radius", 0.05))
        else:
            self.obs_radius = float(self.np_random.uniform(0.04, 0.08))
            x_end = self.x_start + delta_x
            while True:
                # Ponto do braço (do meio do braço superior ao punho) onde ele vai passar mais tarde
                q_future = self.q.copy()
                q_future[0] += self.np_random.uniform(0.15, 0.5)
                pts_future = forward_kinematics_chain(q_future)
                if self.np_random.random() < 0.5:
                    a, b = 0.5 * (pts_future[2] + pts_future[3]), pts_future[3]
                else:
                    a, b = pts_future[3], pts_future[4]
                on_arm = a + self.np_random.uniform(0.0, 1.0) * (b - a)
                # Desvio para qualquer lado, para não bastar decorar uma manobra
                candidate = on_arm + self.np_random.uniform(-0.10, 0.10, size=3)
                start_ok = min_arm_obstacle_clearance(self.q, candidate, self.obs_radius) >= 0.04
                # O copo não pode tapar o caminho da ponta (seria impossível desviar)
                path_ok = segment_point_distance(self.x_start, x_end, candidate) - self.obs_radius >= 0.06
                if start_ok and path_ok:
                    self.obs_center = candidate
                    break

        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        return build_obs(self.q, self.xd_vel, self.obs_center, self.obs_radius)

    def step(self, action: np.ndarray):
        self.step_count += 1
        t = self.step_count * self.dt
        x_des = self.x_start + self.xd_vel * t

        pts = forward_kinematics_chain(self.q)
        x_cur = pts[-1]
        J = position_jacobian(self.q)
        J_pinv, N = damped_pinv_and_nullspace(J)

        # Tarefa primária (CLIK com realimentação proporcional para eliminar deriva)
        kp_task = 15.0
        dq_task = J_pinv @ (self.xd_vel + kp_task * (x_des - x_cur))

        # Tarefa secundária (ação do agente RL projetada no espaço nulo)
        dq_null_raw = np.clip(action, -1.0, 1.0) * self.v_max
        dq_null = limit_nullspace_velocity(self.q, dq_task, N @ dq_null_raw, self.dt)
        dq = dq_task + dq_null

        # Integração articular
        self.q = self.q + dq * self.dt

        # Métricas para a função de recompensa
        clearance = min_arm_obstacle_clearance(self.q, self.obs_center, self.obs_radius)
        manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
        joint_limit_pen = float(np.sum(((self.q - Q_MID) / (Q_MAX - Q_MIN)) ** 2))
        smooth_pen = float(np.sum((dq - self.prev_dq) ** 2))
        null_pen = float(np.sum(dq_null ** 2))  # custo de desviar sem necessidade
        self.prev_dq = dq.copy()

        # Recompensa multi-objetivo
        reward = 0.5 * manip - 0.5 * joint_limit_pen - 0.05 * smooth_pen - 0.1 * null_pen
        terminated = False

        if clearance < 0.0:
            # Colisão com a área vital
            reward -= 100.0
            terminated = True
        elif clearance < self.safe_margin:
            # Penalização suave dentro da zona de segurança (parede virtual)
            reward -= 15.0 * ((self.safe_margin - clearance) / self.safe_margin) ** 2
        else:
            reward += 0.2

        if np.any(self.q < Q_MIN) or np.any(self.q > Q_MAX):
            reward -= 50.0
            terminated = True

        truncated = self.step_count >= self.max_steps
        info = {"clearance": clearance, "task_error": float(np.linalg.norm(x_des - x_cur))}
        return self._get_obs(), float(reward), terminated, truncated, info