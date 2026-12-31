import numpy as np

# Limites articulares nominais do UFactory Lite 6 [rad]
Q_MIN = np.deg2rad([-360, -150, -3.5, -360, -124, -360])
Q_MAX = np.deg2rad([ 360,  150,  300,  360,  124,  360])
Q_MID = 0.5 * (Q_MIN + Q_MAX)
# Postura inicial de referência (Q_BASE) [rad]
Q_REF = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)

# Tabela MDH oficial do UFactory Lite 6: (a, alpha, d, theta_offset) [m, rad]
DH_PARAMS = [
    (0.0,    0.0,        0.2433, 0.0),
    (0.0,   -np.pi / 2,  0.0,   -np.pi / 2),
    (0.200,  np.pi,      0.0,   -np.pi / 2),
    (0.087,  np.pi / 2,  0.2276, 0.0),
    (0.0,    np.pi / 2,  0.0,    0.0),
    (0.0,   -np.pi / 2,  0.0615, 0.0),
]

SEGMENT_NAMES = ("Braço", "Cotovelo-L", "Antebraço", "Punho")


def mdh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Matriz de transformação homogénea (Convenção DH Modificada de Craig)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,    a],
        [st * ca,  ct * ca, -sa,   -sa * d],
        [st * sa,  ct * sa,  ca,    ca * d],
        [0.0,      0.0,      0.0,   1.0]
    ], dtype=np.float64)


def _fk_with_elbow_corner(q: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Calcula as origens das 6 juntas + o canto físico em L do cotovelo (a=87 mm)."""
    T = np.eye(4)
    points = [T[:3, 3].copy()]
    elbow_corner = np.zeros(3, dtype=np.float64)

    for i, (a, alpha, d, offset) in enumerate(DH_PARAMS):
        if i == 3:
            elbow_corner = (T @ np.array([a, 0.0, 0.0, 1.0]))[:3]
        T = T @ mdh_transform(a, alpha, d, q[i] + offset)
        points.append(T[:3, 3].copy())

    return points, elbow_corner


def forward_kinematics_chain(q: np.ndarray) -> list[np.ndarray]:
    """Devolve [base, J1, J2(ombro), J3(cotovelo), J4, J5, J6(ponta)] em metros."""
    points, _ = _fk_with_elbow_corner(q)
    return points


def arm_segments(q: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Os 4 segmentos físicos móveis do Lite 6 (incluindo o canto em L do cotovelo):
      0: ombro -> cotovelo (200 mm)
      1: cotovelo -> canto em L (87 mm)
      2: canto em L -> punho (227.6 mm)
      3: punho -> ponta/flange (61.5 mm)
    """
    pts, corner = _fk_with_elbow_corner(q)
    return [
        (pts[2], pts[3]),
        (pts[3], corner),
        (corner, pts[4]),
        (pts[4], pts[6]),
    ]


def end_effector_pos(q: np.ndarray) -> np.ndarray:
    return forward_kinematics_chain(q)[-1]


def position_jacobian(q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Jacobiano de posição linear J(q) da ponta (3x6)."""
    J = np.zeros((3, 6), dtype=np.float64)
    f0 = end_effector_pos(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        J[:, i] = (end_effector_pos(q + dq) - f0) / eps
    return J


def segment_point_jacobian(q: np.ndarray, seg_idx: int, t_param: float, eps: float = 1e-5) -> np.ndarray:
    """Jacobiano 3x6 de um ponto fixo (seg_idx, t_param em [0, 1]) sobre qualquer elo."""
    a0, b0 = arm_segments(q)[seg_idx]
    p0 = a0 + t_param * (b0 - a0)
    J = np.zeros((3, 6), dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        ai, bi = arm_segments(q + dq)[seg_idx]
        pi = ai + t_param * (bi - ai)
        J[:, i] = (pi - p0) / eps
    return J


def damped_pinv_and_nullspace(J: np.ndarray, damping: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Pseudoinversa amortecida (DLS) e matriz de projeção no espaço nulo N(q)."""
    JJT = J @ J.T
    J_pinv = J.T @ np.linalg.solve(JJT + (damping ** 2) * np.eye(3), np.eye(3))
    N = np.eye(6) - J_pinv @ J
    return J_pinv, N


def limit_nullspace_velocity(
    q: np.ndarray,
    dq_task: np.ndarray,
    dq_null: np.ndarray,
    dt: float,
    margin: float = np.deg2rad(5.0),
    brake_time: float = 0.2,
) -> np.ndarray:
    """
    Limita o espaço nulo por junta (active-set): se uma junta (ex.: q5) chegar
    à margem de segurança, trava só essa junta e projeta o desvio nas restantes
    mantendo J * dq_null = 0 (ponta exata na trajetória).
    """
    horizon = max(brake_time, dt)
    u_hi = np.maximum(Q_MAX - margin - q, 0.0) / horizon - dq_task
    u_lo = np.minimum(Q_MIN + margin - q, 0.0) / horizon - dq_task

    if np.all(dq_null <= u_hi) and np.all(dq_null >= u_lo):
        return dq_null

    J = position_jacobian(q)
    dq_cur = dq_null.copy()
    active: dict[int, float] = {}

    # Com 6 juntas e 3 equações da ponta, podemos fixar até 2 juntas mantendo espaço nulo
    for _ in range(2):
        worst_idx, worst_excess, target_val = -1, 1e-6, 0.0
        for i in range(6):
            if i in active:
                continue
            if dq_cur[i] > u_hi[i] and (dq_cur[i] - u_hi[i]) > worst_excess:
                worst_idx, worst_excess = i, float(dq_cur[i] - u_hi[i])
                target_val = max(float(u_hi[i]), 0.0)
            elif dq_cur[i] < u_lo[i] and (u_lo[i] - dq_cur[i]) > worst_excess:
                worst_idx, worst_excess = i, float(u_lo[i] - dq_cur[i])
                target_val = min(float(u_lo[i]), 0.0)

        if worst_idx == -1:
            break

        active[worst_idx] = target_val
        idxs = list(active.keys())
        E = np.zeros((len(idxs), 6), dtype=np.float64)
        b = np.zeros(3 + len(idxs), dtype=np.float64)
        for row, j_idx in enumerate(idxs):
            E[row, j_idx] = 1.0
            b[3 + row] = active[j_idx]

        A = np.vstack([J, E])
        m = A.shape[0]
        A_pinv = A.T @ np.linalg.solve(A @ A.T + (1e-3 ** 2) * np.eye(m), np.eye(m))
        dq_cur = A_pinv @ b + (np.eye(6) - A_pinv @ A) @ dq_null

    # Rede de segurança final caso >= 3 juntas saturem em simultâneo
    alpha = 1.0
    for i in range(6):
        if dq_cur[i] > u_hi[i] and dq_cur[i] > 1e-9:
            alpha = min(alpha, max(u_hi[i], 0.0) / dq_cur[i])
        elif dq_cur[i] < u_lo[i] and dq_cur[i] < -1e-9:
            alpha = min(alpha, min(u_lo[i], 0.0) / dq_cur[i])
    return max(alpha, 0.0) * dq_cur


def ramp_speed_scales(total_time: float, speed_scale: float, dt: float, ramp_time: float) -> np.ndarray:
    """Fator de velocidade em rampa trapezoidal preservando o comprimento total."""
    ramp_steps = max(int(round(ramp_time / dt)), 1)
    n_steps = int(round(total_time / (speed_scale * dt))) + ramp_steps
    k = np.arange(1, n_steps + 1)
    shape = np.minimum(1.0, np.minimum(k, n_steps + 1 - k) / ramp_steps)
    return shape * total_time / (dt * shape.sum())


def closest_point_on_segment_with_t(
    p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray
) -> tuple[np.ndarray, float]:
    ab = p_b - p_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return p_a.copy(), 0.0
    t = float(np.clip(np.dot(p_obs - p_a, ab) / denom, 0.0, 1.0))
    return p_a + t * ab, t


def closest_point_on_segment(p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray) -> np.ndarray:
    p, _ = closest_point_on_segment_with_t(p_a, p_b, p_obs)
    return p


def segment_point_distance(p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray) -> float:
    return float(np.linalg.norm(p_obs - closest_point_on_segment(p_a, p_b, p_obs)))


def closest_arm_info(q: np.ndarray, obs_center: np.ndarray) -> tuple[int, float, np.ndarray, float]:
    """Devolve (indice_elo, t_no_elo, ponto_3d, distancia_ao_centro) do elo mais próximo."""
    best = (0, 0.0, np.zeros(3), float("inf"))
    for idx, (a, b) in enumerate(arm_segments(q)):
        p, t = closest_point_on_segment_with_t(a, b, obs_center)
        d = float(np.linalg.norm(obs_center - p))
        if d < best[3]:
            best = (idx, t, p, d)
    return best


def closest_arm_point(q: np.ndarray, obs_center: np.ndarray) -> np.ndarray:
    """Ponto do braço (dos 4 elos físicos reais) mais próximo do obstáculo."""
    return closest_arm_info(q, obs_center)[2]


def min_arm_obstacle_clearance(q: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> float:
    """Folga livre mínima [m] entre os elos reais do braço (com canto em L) e o obstáculo."""
    return closest_arm_info(q, obs_center)[3] - obs_radius


def build_obs(q: np.ndarray, xd_vel: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> np.ndarray:
    """Vetor de 23 floats igual no treino, avaliação, RViz2 e robô real."""
    pts = forward_kinematics_chain(q)
    elbow = pts[3]
    J = position_jacobian(q)
    manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
    _, _, p_arm, dist = closest_arm_info(q, obs_center)
    to_obs = obs_center - p_arm
    clearance = dist - obs_radius

    return np.concatenate([
        (q - Q_REF) / 1.0,
        pts[-1] / 0.3,
        xd_vel / 0.05,
        elbow / 0.3,
        (obs_center - elbow) / 0.1,
        to_obs / 0.1,
        np.array([clearance / 0.1, manip / 0.02]),
    ]).clip(-5.0, 5.0).astype(np.float32)