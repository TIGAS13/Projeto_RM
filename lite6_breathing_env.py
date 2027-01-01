import numpy as np
from gymnasium import spaces

from lite6_kinematics import (
    Q_MIN, Q_MAX, Q_MID,
    build_obs,
    damped_pinv_and_nullspace,
    end_effector_pos,
    limit_nullspace_velocity,
    min_arm_obstacle_clearance,
    orientation_error,
    position_jacobian,
)
from lite6_nullspace_env import Lite6NullSpaceEnv, TILT_WEIGHT
from safety_filter import breathing_obstacle, safety_filter


class Lite6BreathingEnv(Lite6NullSpaceEnv):
    """Igual a Lite6NullSpaceEnv, mas o órgão respira e o filtro de segurança pode estar ligado."""

    def __init__(self, use_filter: bool = False, max_time: float = 12.0):
        super().__init__()
        self.use_filter = use_filter
        self.path_time = self.max_steps * self.dt  # duração da trajetória sem esperas [s]
        self.max_time = max_time                   # tempo máximo, contando com as esperas [s]
        self.obs_vel = np.zeros(3)
        # 26 números de build_obs + velocidade vertical do órgão
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.t = 0.0         # tempo real
        self.progress = 0.0  # tempo da trajetória já percorrido (para quando a ponta espera)

        # Respiração diferente em cada episódio
        self.center0 = self.obs_center.copy()
        self.amplitude = self.np_random.uniform(0.004, 0.010)      # 4 a 10 mm
        self.breath_freq = self.np_random.uniform(0.20, 0.33)      # 12 a 20 por minuto
        self.phase = self.np_random.uniform(0.0, 2.0 * np.pi)      # ponto do ciclo em que começa
        self._move_organ()
        return self._get_obs(), {}

    def _move_organ(self):
        self.obs_center, self.obs_vel = breathing_obstacle(
            self.center0, self.t, self.amplitude, self.breath_freq, self.phase
        )

    def _get_obs(self) -> np.ndarray:
        obs = build_obs(self.q, self.xd_vel, self.obs_center, self.obs_radius, self.R_ref)
        return np.append(obs, self.obs_vel[2] / 0.02).astype(np.float32)

    def advance(self, action: np.ndarray, use_filter: bool, push: np.ndarray = np.zeros(6)) -> dict:
        """
        Avança um passo com a inclinação pedida (action). Usado no treino e na avaliação.
        push: velocidades das juntas a somar no espaço nulo (só o gradiente clássico as usa).
        """
        J = position_jacobian(self.q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        error = self.x_start + self.xd_vel * self.progress - end_effector_pos(self.q)
        dq_move = J_pinv @ self.xd_vel      # avançar na linha
        dq_hold = J_pinv @ (15.0 * error)   # corrigir o erro da ponta

        dq_raw = self.null_velocity(action, dq_move + dq_hold, N) + N @ push
        dq_wanted = limit_nullspace_velocity(self.q, dq_move + dq_hold, dq_raw, self.dt)
        dq_null, beta = dq_wanted, 1.0
        if use_filter:
            dq_null, beta = safety_filter(
                self.q, dq_move, dq_hold, dq_raw, N,
                self.obs_center, self.obs_vel, self.obs_radius, self.dt,
            )

        dq = beta * dq_move + dq_hold + dq_null
        self.q = self.q + dq * self.dt
        self.progress += beta * self.dt
        self.t += self.dt
        self._move_organ()

        return {
            "dq": dq,
            "dq_null": dq_null,
            "beta": beta,
            "correction": float(np.linalg.norm(dq_null - dq_wanted)),  # quanto o filtro mudou
            "clearance": min_arm_obstacle_clearance(self.q, self.obs_center, self.obs_radius),
            "task_error": float(np.linalg.norm(error)),
            "limits_ok": bool(np.all(self.q >= Q_MIN) and np.all(self.q <= Q_MAX)),
            "manip": float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0))),
        }

    @property
    def completed(self) -> bool:
        return self.progress >= self.path_time - 1e-9

    @property
    def finished(self) -> bool:
        return self.completed or self.t >= self.max_time - 1e-9

    def step(self, action: np.ndarray):
        info = self.advance(action, self.use_filter)
        clearance = info["clearance"]

        # Recompensa igual à de Lite6NullSpaceEnv...
        joint_limit_pen = float(np.sum(((self.q - Q_MID) / (Q_MAX - Q_MIN)) ** 2))
        smooth_pen = float(np.sum((info["dq"] - self.prev_dq) ** 2))
        tilt_pen = float(np.sum(orientation_error(self.q, self.R_ref) ** 2))
        self.prev_dq = info["dq"].copy()
        reward = 0.5 * info["manip"] - 0.5 * joint_limit_pen - 0.05 * smooth_pen - TILT_WEIGHT * tilt_pen

        # ...mais o custo de precisar do filtro e de fazer a ponta esperar
        reward -= 0.2 * info["correction"] ** 2 + 1.0 * (1.0 - info["beta"])

        terminated = False
        if clearance < 0.0:
            reward -= 100.0
            terminated = True
        elif clearance < self.safe_margin:
            reward -= 15.0 * ((self.safe_margin - clearance) / self.safe_margin) ** 2
        else:
            reward += 0.2
        if not info["limits_ok"]:
            reward -= 50.0
            terminated = True

        return self._get_obs(), float(reward), terminated, self.finished, info
