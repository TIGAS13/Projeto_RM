import numpy as np

# Limites articulares nominais do UFactory Lite 6 [rad] (confirmar no manual/SDK do lab)
# O robô permite q5 até ±124°, mas aqui fica em ±85° para não dobrar demasiado o punho
Q_MIN = np.deg2rad([-360, -150, -3.5, -360, -85, -360])
Q_MAX = np.deg2rad([ 360,  150,  300,  360,  85,  360])
Q_MID = 0.5 * (Q_MIN + Q_MAX)
# Postura inicial de referência (Q_BASE) [rad]
Q_REF = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)


# Volume do braço: esferas (elo, x, y, z, raio) no referencial de cada elo [m].
# Ajustadas às malhas de colisão oficiais (xArm-Developer/xarm_ros2, meshes/lite6/collision),
# de forma a conter todo o braço. Incluem a pinça.
ARM_SPHERES = np.array([
    (2, 0.181, -0.029, 0.066, 0.035),
    (2, 0.001, 0.000, 0.095, 0.048),
    (2, 0.048, -0.000, 0.112, 0.050),
    (2, 0.117, 0.023, 0.112, 0.045),
    (2, 0.121, -0.027, 0.116, 0.047),
    (2, 0.193, 0.014, 0.066, 0.042),
    (2, 0.220, -0.006, 0.075, 0.043),
    (2, 0.187, 0.002, 0.107, 0.049),
    (3, 0.088, -0.013, 0.000, 0.047),
    (3, 0.001, 0.000, 0.009, 0.043),
    (3, -0.001, 0.000, -0.025, 0.046),
    (3, 0.056, 0.023, 0.006, 0.047),
    (3, 0.039, -0.028, -0.006, 0.042),
    (4, -0.001, -0.057, -0.076, 0.054),
    (4, 0.000, -0.058, -0.009, 0.051),
    (4, 0.004, 0.004, -0.097, 0.048),
    (4, -0.027, -0.010, -0.120, 0.048),
    (4, 0.009, -0.036, -0.123, 0.047),
    (4, 0.000, 0.001, -0.161, 0.054),
    (5, 0.001, 0.006, 0.015, 0.053),
    (5, -0.000, 0.007, -0.002, 0.054),
    (6, 0.000, -0.000, -0.010, 0.041),
    # Gripper Lite (uflite_gripper)
    (6, -0.003, 0.004, 0.006, 0.041),
    (6, 0.004, 0.019, 0.050, 0.036),
    (6, 0.003, -0.004, 0.006, 0.041),
    (6, -0.002, -0.020, 0.050, 0.036),
])
# Distância da flange à ponta da pinça Gripper Lite [m]. A "ponta" do projeto é a da pinça.
TOOL_LENGTH = 0.0836
TILT_MAX = np.deg2rad(30.0)  # inclinação máxima que a rede pode pedir à pinça [rad]
TILT_FAR = 0.045             # com mais folga do que isto [m], a pinça fica direita
TILT_NEAR = 0.01             # com menos folga do que isto [m], a rede pode usar a inclinação toda
TILT_RATE = 0.6               # rapidez com que a inclinação pedida muda [rad/s]
SPHERE_LINK = ARM_SPHERES[:, 0].astype(int)
SPHERE_POS = ARM_SPHERES[:, 1:4]
SPHERE_RADIUS = ARM_SPHERES[:, 4]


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


# Tabela MDH nominal do UFactory Lite 6: (a, alpha, d, theta_offset)
DH_PARAMS = [
    (0.0,    0.0,        0.2433, 0.0),
    (0.0,   -np.pi / 2,  0.0,   -np.pi / 2),
    (0.200,  np.pi,      0.0,   -np.pi / 2),
    (0.087,  np.pi / 2,  0.2276, 0.0),
    (0.0,    np.pi / 2,  0.0,    0.0),
    (0.0,   -np.pi / 2,  0.0615, 0.0),
]


def link_frames(q: np.ndarray) -> np.ndarray:
    """Matrizes T_i^0 (7x4x4): a da base e a de cada elo, vistas da base."""
    T = np.eye(4)
    frames = [T]
    for i, (a, alpha, d, offset) in enumerate(DH_PARAMS):
        T = T @ mdh_transform(a, alpha, d, q[i] + offset)
        frames.append(T)
    return np.array(frames)


def forward_kinematics_chain(q: np.ndarray) -> list[np.ndarray]:
    """
    Posições 3D [x, y, z] (em metros) da base e das origens de cada junta, até à ponta.
    points[0]=base, points[2]=ombro, points[3]=cotovelo, points[6]=ponta
    """
    frames = link_frames(q)
    points = [T[:3, 3].copy() for T in frames]
    points[-1] = points[-1] + TOOL_LENGTH * frames[-1][:3, 2]
    return points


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


def tool_rotation(q: np.ndarray) -> np.ndarray:
    """Orientação da pinça: matriz 3x3 com os seus eixos nas colunas."""
    return link_frames(q)[-1][:3, :3]


def orientation_error(q: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Rotação que falta para a pinça voltar à orientação R_ref (vetor; ângulos pequenos em rad)."""
    R = tool_rotation(q)
    return 0.5 * sum(np.cross(R[:, i], R_ref[:, i]) for i in range(3))


def next_tilt(tilt: np.ndarray, action: np.ndarray, clearance: float, max_step: float) -> np.ndarray:
    """
    Inclinação pedida à pinça, em torno de x e de y da base [rad].
    A rede (action) escolhe para que lado e quanto; a folga ao órgão decide se conta:
    longe do órgão o fator é 0 e a pinça fica como no movimento sem desvio.
    Muda no máximo max_step de cada vez, para a pinça não rodar de repente.
    """
    wanted = np.clip(action, -1.0, 1.0) * TILT_MAX
    size = np.linalg.norm(wanted)
    if size > TILT_MAX:
        wanted = wanted * TILT_MAX / size
    factor = np.clip((TILT_FAR - clearance) / (TILT_FAR - TILT_NEAR), 0.0, 1.0)
    return tilt + np.clip(factor * wanted - tilt, -max_step, max_step)


def tilted(R_ref: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    """Orientação R_ref depois de inclinada (fórmula de Rodrigues, com o eixo na horizontal)."""
    angle = np.linalg.norm(tilt)
    if angle < 1e-9:
        return R_ref
    x, y = tilt / angle
    K = np.array([[0.0, 0.0, y], [0.0, 0.0, -x], [-y, x, 0.0]])
    return (np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K) @ R_ref


def rotation_angle(q: np.ndarray, R_ref: np.ndarray) -> float:
    """Quantos graus a pinça está rodada em relação a R_ref."""
    cos_angle = (np.trace(R_ref.T @ tool_rotation(q)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def keep_orientation(q: np.ndarray, R_ref: np.ndarray, dq_task: np.ndarray, N: np.ndarray) -> np.ndarray:
    """
    2.ª prioridade: usa o espaço nulo para levar a pinça à orientação R_ref sem mexer a ponta.
    J_w (3x6) dá a velocidade de rotação da pinça: cada coluna é o eixo de uma junta.
    """
    J_w = link_frames(q)[1:, :3, 2].T
    wanted = 5.0 * orientation_error(q, R_ref) - J_w @ dq_task
    A = J_w @ N
    return N @ (A.T @ np.linalg.inv(A @ A.T + 0.02**2 * np.eye(3)) @ wanted)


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


def arm_sphere_centers(q: np.ndarray) -> np.ndarray:
    """Centros das esferas do braço, vistos da base."""
    T = link_frames(q)[SPHERE_LINK]
    return np.einsum("nij,nj->ni", T[:, :3, :3], SPHERE_POS) + T[:, :3, 3]


def arm_to_obstacle(q: np.ndarray, obs_center: np.ndarray) -> tuple[np.ndarray, float]:
    """Da superfície do braço ao centro do obstáculo: direção (vetor unitário) e distância."""
    diff = obs_center - arm_sphere_centers(q)
    center_dist = np.linalg.norm(diff, axis=1)
    surface_dist = center_dist - SPHERE_RADIUS
    i = int(np.argmin(surface_dist))
    return diff[i] / max(center_dist[i], 1e-9), float(surface_dist[i])


def min_arm_obstacle_clearance(q: np.ndarray, obs_center: np.ndarray, obs_radius: float) -> float:
    """Folga (em metros) entre a superfície do braço e a do obstáculo. Negativa = colisão."""
    return arm_to_obstacle(q, obs_center)[1] - obs_radius


def build_obs(
    q: np.ndarray, xd_vel: np.ndarray, obs_center: np.ndarray, obs_radius: float, R_ref: np.ndarray
) -> np.ndarray:
    """
    Vetor de 26 números que a rede vê. É o mesmo no treino, na avaliação e no robô.
    Cada grupo é dividido por um valor típico, para todos ficarem com escala parecida.
    """
    pts = forward_kinematics_chain(q)
    elbow = pts[3]
    J = position_jacobian(q)
    manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
    direction, distance = arm_to_obstacle(q, obs_center)
    to_obs = direction * distance
    clearance = distance - obs_radius

    return np.concatenate([
        (q - Q_REF) / 1.0,                        # juntas, em torno da postura inicial (6)
        pts[-1] / 0.3,                            # ponta (3)
        xd_vel / 0.05,                            # velocidade desejada da ponta (3)
        elbow / 0.3,                              # cotovelo (3)
        (obs_center - elbow) / 0.1,               # do cotovelo ao copo (3)
        to_obs / 0.1,                             # do ponto mais próximo do braço ao copo (3)
        np.array([clearance / 0.1, manip / 0.02]),  # folga e manipulabilidade (2)
        orientation_error(q, R_ref) / 0.3,        # quanto a pinça está rodada (3)
    ]).clip(-5.0, 5.0).astype(np.float32)
