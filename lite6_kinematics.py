import numpy as np

# Limites articulares nominais do UFactory Lite 6 [rad] (confirmar no manual/SDK do lab)
Q_MIN = np.deg2rad([-360, -150, -3.5, -360, -124, -360])
Q_MAX = np.deg2rad([ 360,  150,  300,  360,  124,  360])
Q_MID = 0.5 * (Q_MIN + Q_MAX)
# Postura inicial de referência (Q_BASE) [rad]
Q_REF = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)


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


def forward_kinematics_chain(q: np.ndarray) -> list[np.ndarray]:
    """
    Devolve as posições 3D [x, y, z] (em metros) das origens de cada junta
    desde a base até ao efetuador final.
    """
    # Tabela MDH nominal do UFactory Lite 6: (a, alpha, d, theta_offset)
    dh_params = [
        (0.0,    0.0,        0.2433, 0.0),
        (0.0,   -np.pi / 2,  0.0,   -np.pi / 2),
        (0.200,  np.pi,      0.0,   -np.pi / 2),
        (0.087,  np.pi / 2,  0.2276, 0.0),
        (0.0,    np.pi / 2,  0.0,    0.0),
        (0.0,   -np.pi / 2,  0.0615, 0.0),
    ]

    T = np.eye(4)
    points = [T[:3, 3].copy()]  # Base (0, 0, 0)

    for i, (a, alpha, d, offset) in enumerate(dh_params):
        T = T @ mdh_transform(a, alpha, d, q[i] + offset)
        points.append(T[:3, 3].copy())

    return points  # points[0]=base, points[2]=ombro, points[3]=cotovelo, points[6]=ponta


def end_effector_pos(q: np.ndarray) -> np.ndarray:
    return forward_kinematics_chain(q)[-1]


def position_jacobian(q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Jacobiano de posição linear J(q) de dimensão 3x6."""
    J = np.zeros((3, 6), dtype=np.float64)
    f0 = end_effector_pos(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        J[:, i] = (end_effector_pos(q + dq) - f0) / eps
    return J


def damped_pinv_and_nullspace(J: np.ndarray, damping: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula a pseudoinversa amortecida (DLS) e a matriz de projeção no espaço nulo N(q).
    """
    JJT = J @ J.T
    J_pinv = J.T @ np.linalg.inv(JJT + (damping ** 2) * np.eye(3))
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
    Reduz a velocidade no espaço nulo (já projetada por N) para que nenhuma junta
    entre na margem de segurança antes do limite articular.
    Usa um único fator alpha em [0, 1]: a direção mantém-se e J*(alpha*dq_null) = 0.
    A velocidade permitida é (ângulo que falta) / brake_time: a junta trava aos poucos.
    """
    horizon = max(brake_time, dt)
    alpha = 1.0
    for i in range(6):
        if dq_null[i] > 0.0:
            room = max(Q_MAX[i] - margin - q[i], 0.0)
        elif dq_null[i] < 0.0:
            room = min(Q_MIN[i] + margin - q[i], 0.0)
        else:
            continue
        # Maior alpha que respeita: (dq_task + alpha * dq_null) * horizon = room
        alpha = min(alpha, (room / horizon - dq_task[i]) / dq_null[i])
    return max(alpha, 0.0) * dq_null


def ramp_speed_scales(total_time: float, speed_scale: float, dt: float, ramp_time: float) -> np.ndarray:
    """
    Fator de velocidade de cada passo: sobe de ~0 a speed_scale, mantém-se e volta a ~0.
    A soma de (fator * dt) é total_time, por isso a trajetória percorrida é a mesma.
    """
    ramp_steps = max(int(round(ramp_time / dt)), 1)
    n_steps = int(round(total_time / (speed_scale * dt))) + ramp_steps
    k = np.arange(1, n_steps + 1)
    shape = np.minimum(1.0, np.minimum(k, n_steps + 1 - k) / ramp_steps)
    return shape * total_time / (dt * shape.sum())


def closest_point_on_segment(p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray) -> np.ndarray:
    """Ponto do segmento [p_a, p_b] (elo) mais próximo do centro do obstáculo."""
    ab = p_b - p_a
    denom = np.dot(ab, ab)
    if denom < 1e-12:
        return p_a
    t = np.clip(np.dot(p_obs - p_a, ab) / denom, 0.0, 1.0)
    return p_a + t * ab


def segment_point_distance(p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray) -> float:
    """Distância mínima entre o segmento de reta [p_a, p_b] (elo) e o centro do obstáculo."""
    return float(np.linalg.norm(p_obs - closest_point_on_segment(p_a, p_b, p_obs)))


def closest_arm_point(q: np.ndarray, obs_center: np.ndarray) -> np.ndarray:
    """Ponto do braço (dos três elos móveis) mais próximo do centro do obstáculo."""
    pts = forward_kinematics_chain(q)
    # Segmentos relevantes do braço: ombro->cotovelo (2->3), cotovelo->antebraço (3->4), punho (4->6)
    segments = [(pts[2], pts[3]), (pts[3], pts[4]), (pts[4], pts[6])]
    candidates = [closest_point_on_segment(a, b, obs_center) for a, b in segments]
    return min(candidates, key=lambda p: np.linalg.norm(obs_center - p))


def min_arm_obstacle_clearance(q: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> float:
    """
    Distância livre mínima (em metros) entre os elos móveis do braço e a superfície do obstáculo.
    """
    return float(np.linalg.norm(obs_center - closest_arm_point(q, obs_center))) - obs_radius


def build_obs(q: np.ndarray, xd_vel: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> np.ndarray:
    """
    Vetor de 23 números que a rede vê. É o mesmo no treino, na avaliação e no robô.
    Cada grupo é dividido por um valor típico, para todos ficarem com escala parecida.
    """
    pts = forward_kinematics_chain(q)
    elbow = pts[3]
    J = position_jacobian(q)
    manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
    to_obs = obs_center - closest_arm_point(q, obs_center)
    clearance = float(np.linalg.norm(to_obs)) - obs_radius

    return np.concatenate([
        (q - Q_REF) / 1.0,                        # juntas, em torno da postura inicial (6)
        pts[-1] / 0.3,                            # ponta (3)
        xd_vel / 0.05,                            # velocidade desejada da ponta (3)
        elbow / 0.3,                              # cotovelo (3)
        (obs_center - elbow) / 0.1,               # do cotovelo ao copo (3)
        to_obs / 0.1,                             # do ponto mais próximo do braço ao copo (3)
        np.array([clearance / 0.1, manip / 0.02]),  # folga e manipulabilidade (2)
    ]).clip(-5.0, 5.0).astype(np.float32)


if __name__ == "__main__":
    # Teste rápido de validação da projeção no espaço nulo
    q_test = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0])
    x_init = end_effector_pos(q_test)
    dt = 0.02

    for _ in range(100):
        J = position_jacobian(q_test)
        _, N = damped_pinv_and_nullspace(J)
        q_dot_null = N @ np.array([0.5, -0.3, 0.4, 0.2, -0.5, 0.1])  # movimento apenas no espaço nulo
        q_test = q_test + q_dot_null * dt

    x_final = end_effector_pos(q_test)
    print(f"Desvio da ponta após 2s de movimento no espaço nulo: {np.linalg.norm(x_final - x_init)*1000:.3f} mm")