import json

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    Q_REF,
    TILT_RATE,
    build_obs,
    damped_pinv_and_nullspace,
    end_effector_pos,
    keep_orientation,
    min_arm_obstacle_clearance,
    next_tilt,
    position_jacobian,
    rotation_angle,
    tilted,
    tool_rotation,
)
from safety_filter import breathing_obstacle, safety_filter

# ================= CONFIGURAÇÃO =================
MODEL_PATH = "ppo_lite6_nullspace"
OUT_FILE = "movimentos.json"                 # Lido por executar_lite6.py
N_POINTS = 36                                # Pontos enviados ao robô (mais pontos = linha mais exata)

Q_BASE = Q_REF                               # Postura inicial
SPEED_SCALE = 0.40                           # Fração da velocidade de treino
RAMP_TIME = 1.0                              # Tempo para acelerar e travar [s]
MAX_JOINT_VEL = 0.50                         # Limite de velocidade articular [rad/s]
Z_MIN_TABLE = 0.05                           # Altura mínima da ponta [m]
# Pontos por onde a ponta passa, em relação ao início [m]: 30 cm de um lado ao outro
PATH = np.array([[0.0, 0.15, 0.0], [0.0, -0.15, 0.0], [0.0, 0.0, 0.0]])
TIP_SPEED = 0.045                            # Velocidade da ponta no treino [m/s], antes de SPEED_SCALE
DT = 0.01                                    # Passo da simulação [s]
MAX_TIME = 180.0                             # Desiste se não acabar neste tempo [s]

# Órgão virtual (o robô não o sente: a posição é escolhida aqui)
ORGAN_CENTER = np.array([0.35, -0.10, 0.41]) # [m], na base do robô: x=frente, y=lado, z=altura
ORGAN_RADIUS = 0.04                          # Raio do órgão [m]
AMPLITUDE = 0.010                            # Sobe e desce 10 mm
BREATH_FREQ = 0.25                           # 15 respirações por minuto [Hz]
MAX_NULL_ACC = 2.0                           # O desvio muda de velocidade no máximo a este ritmo [rad/s²]
MAX_JOINT_ACC = 5.0                          # Recusa movimentos mais bruscos do que isto [rad/s²]
# ================================================


def simulate(avoid: bool):
    """
    Simula o movimento em tempo real do robô. Devolve ângulos, folga e velocidade da ponta.
    avoid=False: a pinça mantém sempre a mesma orientação e o braço ignora o órgão.
    avoid=True: a ponta faz o mesmo caminho e a pinça só se inclina para o braço não tocar no órgão.
    """
    model = PPO.load(MODEL_PATH)
    q = Q_BASE.copy()
    R_ref = tool_rotation(q)  # orientação que a pinça deve manter
    tilt = np.zeros(2)
    x_home = end_effector_pos(q)
    x_start, target = x_home, 0
    accel = SPEED_SCALE / RAMP_TIME  # quanto a velocidade pode subir por segundo
    speed, t = 0.0, 0.0
    dq_null = np.zeros(6)
    waypoints, clearances, speeds = [q.copy()], [], []

    progress = 0.0  # tempo já percorrido no troço atual

    while target < len(PATH):
        x_end = x_home + PATH[target]
        segment_time = np.linalg.norm(x_end - x_start) / TIP_SPEED
        xd_vel = (x_end - x_start) / segment_time
        if progress >= segment_time - 1e-4:
            x_start, target, progress, speed = x_end, target + 1, 0.0, 0.0  # troço seguinte
            continue
        if t > MAX_TIME:
            raise RuntimeError("A ponta ficou à espera demasiado tempo. Muda ORGAN_CENTER.")
        organ, organ_vel = breathing_obstacle(ORGAN_CENTER, t, AMPLITUDE, BREATH_FREQ)

        # Velocidade da ponta: acelera aos poucos (também depois de esperar) e trava no fim
        remaining = segment_time - progress
        speed_end = np.sqrt(2.0 * accel * remaining)
        speed = min(SPEED_SCALE, speed + accel * DT, speed_end)

        J = position_jacobian(q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        error = x_start + xd_vel * progress - end_effector_pos(q)
        dq_move = J_pinv @ (xd_vel * speed)
        dq_hold = J_pinv @ (5.0 * error)

        if avoid:
            # A rede escolhe a inclinação da pinça; o tempo aqui passa mais devagar do que no treino
            action, _ = model.predict(build_obs(q, xd_vel, organ, ORGAN_RADIUS, R_ref), deterministic=True)
            clearance = min_arm_obstacle_clearance(q, organ, ORGAN_RADIUS)
            tilt = next_tilt(tilt, action, clearance, TILT_RATE * SPEED_SCALE * DT)

        beta = 1.0
        dq_wanted = keep_orientation(q, tilted(R_ref, tilt), dq_move + dq_hold, N)
        if not avoid:
            dq_null = dq_wanted
        else:
            dq_null, beta = safety_filter(
                q, dq_move, dq_hold, dq_wanted, N, organ, organ_vel, ORGAN_RADIUS, DT, v_max=MAX_JOINT_VEL,
                dq_null_prev=dq_null, max_null_step=MAX_NULL_ACC * DT,
            )

        dq = beta * dq_move + dq_hold + dq_null
        q = q + dq * DT
        speed *= beta
        progress += speed * DT
        t += DT

        # Se algo falhar aqui, o ficheiro não é gerado
        organ, _ = breathing_obstacle(ORGAN_CENTER, t, AMPLITUDE, BREATH_FREQ)
        clearance = min_arm_obstacle_clearance(q, organ, ORGAN_RADIUS)
        if avoid and clearance < 0.0:
            raise RuntimeError(f"t={t:.2f} s: folga negativa ({clearance * 1000:.1f} mm).")
        if np.any(q < Q_MIN) or np.any(q > Q_MAX):
            raise RuntimeError(f"t={t:.2f} s: limite articular ultrapassado.")
        if np.max(np.abs(dq)) > 1.5 * MAX_JOINT_VEL:
            raise RuntimeError(f"t={t:.2f} s: junta demasiado rápida ({np.max(np.abs(dq)):.2f} rad/s).")
        if end_effector_pos(q)[2] < Z_MIN_TABLE:
            raise RuntimeError(f"t={t:.2f} s: ponta demasiado baixa.")

        waypoints.append(q.copy())
        clearances.append(clearance * 1000.0)
        speeds.append(100.0 * speed / SPEED_SCALE)

    return np.array(waypoints), np.array(clearances), np.array(speeds)


def choose_points(waypoints: np.ndarray) -> np.ndarray:
    """Escolhe poucos pontos do movimento: igualmente espaçados no tempo, mais os dois extremos do percurso."""
    y = np.array([end_effector_pos(q)[1] for q in waypoints])
    even = np.linspace(0, len(waypoints) - 1, N_POINTS + 1).round().astype(int)
    return np.unique(np.r_[even, y.argmax(), y.argmin()])


def verify(points: np.ndarray) -> tuple[float, float, float]:
    """
    Entre pontos, o robô interpola os ângulos. Devolve o maior desvio da ponta em relação à linha,
    a menor folga (com o órgão em qualquer altura da respiração) e a maior rotação da pinça.
    """
    start = end_effector_pos(points[0])
    R_ref = tool_rotation(points[0])
    line_error, clearance, rotation = 0.0, np.inf, 0.0
    for q_a, q_b in zip(points[:-1], points[1:]):
        for s in np.linspace(0.0, 1.0, 15):
            q = q_a + s * (q_b - q_a)
            tip = end_effector_pos(q)
            line_error = max(line_error, np.hypot(tip[0] - start[0], tip[2] - start[2]))
            rotation = max(rotation, rotation_angle(q, R_ref))
            for dz in np.linspace(-AMPLITUDE, AMPLITUDE, 5):
                organ = ORGAN_CENTER + np.array([0.0, 0.0, dz])
                clearance = min(clearance, min_arm_obstacle_clearance(q, organ, ORGAN_RADIUS))
    return line_error * 1000.0, clearance * 1000.0, rotation


def main():
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    movements = {
        "orgao": {
            "centro_m": ORGAN_CENTER.tolist(),
            "raio_m": ORGAN_RADIUS,
            "amplitude_m": AMPLITUDE,
            "frequencia_hz": BREATH_FREQ,
        }
    }
    for name, avoid, color in (("sem_desvio", False, "tab:red"), ("com_desvio", True, "tab:blue")):
        waypoints, clearances, speeds = simulate(avoid)
        index = choose_points(waypoints)
        points = waypoints[index]
        y = np.array([end_effector_pos(q)[1] for q in points])
        line_error, clearance, rotation = verify(points)
        if avoid and clearance < 5.0:
            raise RuntimeError(f"Folga insuficiente entre pontos ({clearance:.1f} mm). Muda ORGAN_CENTER.")

        # Velocidade de cada troço: a da junta que mais roda, para durar o mesmo que na simulação
        seconds = np.diff(index) * DT
        joint_speeds = np.abs(np.diff(points, axis=0)).max(axis=1) / seconds
        movements[name] = {
            "angulos_graus": np.rad2deg(points).round(3).tolist(),
            "ponta_mm": [(end_effector_pos(q) * 1000.0).round(1).tolist() for q in points],
            "inversoes": [int(y.argmax()), int(y.argmin())],  # pontos em que a ponta volta para trás
            "velocidades_graus_s": np.rad2deg(joint_speeds).round(3).tolist(),
        }
        print(
            f"{name}: {len(points)} pontos, {seconds.sum():.0f} s | desvio da linha={line_error:.2f} mm | "
            f"folga mínima={clearance:.0f} mm | rotação máx. da pinça={rotation:.1f}° | velocidade máx.={np.rad2deg(joint_speeds.max()):.0f} °/s"
        )
        t = np.arange(1, len(speeds) + 1) * DT
        ax1.plot(t, clearances, color=color, label=name)
        ax2.plot(t, [rotation_angle(q, tool_rotation(Q_BASE)) for q in waypoints[1:]], color=color)
        ax3.plot(t, speeds, color=color)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(movements, f)
    print(f"Ficheiro gerado: {OUT_FILE}")

    ax1.axhline(0.0, color="k", ls="--", lw=1)
    ax1.set_ylabel("Folga [mm]")
    ax1.set_title("Folga ao órgão (< 0 = tocaria no órgão)")
    ax1.legend()
    ax1.grid(True)
    ax2.set_ylabel("Rotação da pinça [°]")
    ax2.grid(True)
    ax3.set_ylabel("Velocidade da ponta [%]")
    ax3.set_xlabel("Tempo [s]")
    ax3.grid(True)
    fig.tight_layout()
    fig.savefig("previsao.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
