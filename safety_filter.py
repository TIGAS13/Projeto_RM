import numpy as np

from lite6_kinematics import limit_nullspace_velocity, min_arm_obstacle_clearance


def breathing_obstacle(center: np.ndarray, t: float, amplitude: float, freq: float, phase: float = 0.0):
    """Posição e velocidade do centro do órgão, que oscila na vertical com a respiração."""
    w = 2.0 * np.pi * freq
    up = np.array([0.0, 0.0, 1.0])
    pos = center + amplitude * np.sin(w * t + phase) * up
    vel = amplitude * w * np.cos(w * t + phase) * up
    return pos, vel


def clearance_gradient(q: np.ndarray, obs_center: np.ndarray, obs_radius: float, eps: float = 1e-5):
    """Folga d e quanto ela muda ao rodar cada junta (mexer e medir, como no Jacobiano)."""
    d = min_arm_obstacle_clearance(q, obs_center, obs_radius)
    grad = np.zeros(6)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        grad[i] = (min_arm_obstacle_clearance(q + dq, obs_center, obs_radius) - d) / eps
    return d, grad


def organ_rate(q: np.ndarray, d: float, obs_center: np.ndarray, obs_vel: np.ndarray, obs_radius: float) -> float:
    """Quanto muda a folga por segundo só porque o órgão se mexe."""
    eps = 1e-5
    return (min_arm_obstacle_clearance(q, obs_center + eps * obs_vel, obs_radius) - d) / eps


def tip_speed_factor(
    grad: np.ndarray, dq_move: np.ndarray, dq_other: np.ndarray, d_rate_obs: float, min_rate: float
) -> float:
    """Maior beta em [0, 1] que cumpre a regra (1 = ponta normal, 0 = ponta parada)."""
    move_effect = grad @ dq_move
    if move_effect >= 0.0:
        return 1.0
    available = grad @ dq_other + d_rate_obs - min_rate
    return float(np.clip(available / -move_effect, 0.0, 1.0))


def safety_filter(
    q: np.ndarray,
    dq_move: np.ndarray,
    dq_hold: np.ndarray,
    dq_null: np.ndarray,
    N: np.ndarray,
    obs_center: np.ndarray,
    obs_vel: np.ndarray,
    obs_radius: float,
    dt: float,
    v_max: float = 1.2,
    gamma: float = 5.0,
    d_safe: float = 0.02,
    dq_null_prev: np.ndarray = None,
    max_null_step: float = np.inf,
):
    """
    Impõe a regra (CBF): velocidade da folga >= -gamma * (folga - d_safe).
    1.º corrige o desvio no espaço nulo; 2.º, se não chegar, abranda a ponta.
    dq_move avança a ponta na linha (pode ser travado); dq_hold corrige o erro (nunca é desligado).
    d_safe deve ser pelo menos o movimento total do órgão (2 x amplitude).
    Devolve o desvio corrigido e beta em [0, 1] (1 = ponta normal, 0 = ponta parada).
    """
    d, grad = clearance_gradient(q, obs_center, obs_radius)

    d_rate_obs = organ_rate(q, d, obs_center, obs_vel, obs_radius)
    min_rate = -gamma * (d - d_safe)

    # 1. Menor correção no espaço nulo que faz cumprir a regra
    missing = min_rate - (grad @ (dq_move + dq_hold + dq_null) + d_rate_obs)
    direction = N @ grad
    strength = grad @ direction
    if missing > 0.0 and strength > 1e-6:
        dq_null = dq_null + direction * missing / strength
        peak = np.max(np.abs(dq_null))
        if peak > v_max:
            dq_null = dq_null * v_max / peak
    # No robô, o desvio não pode mudar de repente de um passo para o outro
    if dq_null_prev is not None:
        change = dq_null - dq_null_prev
        peak = np.max(np.abs(change))
        if peak > max_null_step:
            dq_null = N @ (dq_null_prev + change * max_null_step / peak)

    # Respeita os limites das juntas com a ponta a avançar e também com ela parada
    dq_null = limit_nullspace_velocity(q, dq_move + dq_hold, dq_null, dt)
    dq_null = limit_nullspace_velocity(q, dq_hold, dq_null, dt)

    # 2. Se ainda não chega, a ponta abranda (ou para) até ser seguro
    beta = tip_speed_factor(grad, dq_move, dq_hold + dq_null, d_rate_obs, min_rate)
    return dq_null, beta