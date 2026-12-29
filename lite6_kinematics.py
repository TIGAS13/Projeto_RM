import numpy as np

# Limites articulares nominais do UFactory Lite 6 [rad] (confirmar no manual/SDK do lab)
Q_MIN = np.deg2rad([-360, -150, -3.5, -360, -124, -360])
Q_MAX = np.deg2rad([ 360,  150,  300,  360,  124,  360])
Q_MID = 0.5 * (Q_MIN + Q_MAX)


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


def segment_point_distance(p_a: np.ndarray, p_b: np.ndarray, p_obs: np.ndarray) -> float:
    """Distância mínima entre o segmento de reta [p_a, p_b] (elo) e o centro do obstáculo."""
    ab = p_b - p_a
    denom = np.dot(ab, ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p_obs - p_a))
    t = np.clip(np.dot(p_obs - p_a, ab) / denom, 0.0, 1.0)
    closest = p_a + t * ab
    return float(np.linalg.norm(p_obs - closest))


def min_arm_obstacle_clearance(q: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> float:
    """
    Distância livre mínima (em metros) entre os elos móveis do braço e a superfície do obstáculo.
    """
    pts = forward_kinematics_chain(q)
    # Segmentos relevantes do braço: ombro->cotovelo (2->3), cotovelo->antebraço (3->4), punho (4->6)
    segments = [(pts[2], pts[3]), (pts[3], pts[4]), (pts[4], pts[6])]
    min_dist = min(segment_point_distance(a, b, obs_center) for a, b in segments)
    return min_dist - obs_radius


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