import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from export_for_studio import (
    MAX_JOINT_VEL,
    OBS_RADIUS_EFF,
    Q_BASE,
    RAMP_TIME,
    SPEED_SCALE,
    V_MAX_NULL,
    Z_MIN_TABLE,
    write_studio_script,
)
from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    build_obs,
    damped_pinv_and_nullspace,
    end_effector_pos,
    min_arm_obstacle_clearance,
    position_jacobian,
)
from safety_filter import breathing_obstacle, safety_filter

# ================= CONFIGURAÇÃO =================
MODEL_PATH = "ppo_lite6_nullspace"
# Pontos por onde a ponta passa, em relação ao início [m]: 28 cm de um lado ao outro
PATH = np.array([[0.0, 0.18, 0.0], [0.0, -0.10, 0.0], [0.0, 0.18, 0.0], [0.0, 0.0, 0.0]])
TIP_SPEED = 0.045                            # Velocidade da ponta no treino [m/s], antes de SPEED_SCALE
DT = 0.01                                    # 100 Hz
MAX_TIME = 180.0                             # Desiste se não acabar neste tempo [s]

# Órgão virtual (o robô não o sente: a posição é escolhida aqui)
ORGAN_CENTER = np.array([0.30, 0.11, 0.36])  # [m], na base do robô
AMPLITUDE = 0.010                            # Sobe e desce 10 mm
BREATH_FREQ = 0.25                           # 15 respirações por minuto [Hz]
Q5_LIMIT = np.deg2rad(80.0)                   # Punho: evita dobrar a ferramenta contra o antebraço (robô: 124°)
MAX_NULL_ACC = 2.0                           # O desvio muda de velocidade no máximo a este ritmo [rad/s²]
MAX_JOINT_ACC = 5.0                          # Recusa movimentos mais bruscos do que isto [rad/s²]
# ================================================

# Q_MIN e Q_MAX são partilhados: isto aperta o limite também no limitador e no filtro
Q_MIN[4], Q_MAX[4] = -Q5_LIMIT, Q5_LIMIT


def simulate(avoid: bool):
    """
    Simula o movimento em tempo real do robô. Devolve ângulos, folga e velocidade da ponta.
    avoid=False: a ponta faz o mesmo caminho, mas o braço ignora o órgão (só para comparar).
    """
    model = PPO.load(MODEL_PATH)
    q = Q_BASE.copy()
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
        is_last = target == len(PATH) - 1
        null_scale = min(SPEED_SCALE, accel * (t + DT), speed_end if is_last else SPEED_SCALE)

        J = position_jacobian(q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        error = x_start + xd_vel * progress - end_effector_pos(q)
        dq_move = J_pinv @ (xd_vel * speed)
        dq_hold = J_pinv @ (5.0 * error)

        beta = 1.0
        if avoid:
            action, _ = model.predict(build_obs(q, xd_vel, organ, OBS_RADIUS_EFF), deterministic=True)
            dq_raw = np.clip(action, -1.0, 1.0) * V_MAX_NULL * null_scale
            dq_null, beta = safety_filter(
                q, dq_move, dq_hold, N @ dq_raw, N, organ, organ_vel, OBS_RADIUS_EFF, DT, v_max=MAX_JOINT_VEL,
                dq_null_prev=dq_null, max_null_step=MAX_NULL_ACC * DT,
            )

        dq = beta * dq_move + dq_hold + dq_null
        q = q + dq * DT
        speed *= beta
        progress += speed * DT
        t += DT

        # Se algo falhar aqui, o ficheiro não é gerado
        organ, _ = breathing_obstacle(ORGAN_CENTER, t, AMPLITUDE, BREATH_FREQ)
        clearance = min_arm_obstacle_clearance(q, organ, OBS_RADIUS_EFF)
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


def report_and_write(name: str, out_file: str, avoid: bool):
    waypoints, clearances, speeds = simulate(avoid)
    vel = np.diff(waypoints, axis=0) / DT
    acc = np.diff(np.vstack([np.zeros(6), vel, np.zeros(6)]), axis=0) / DT
    print(
        f"{name}: duração={len(vel) * DT:.1f} s | Folga mín={clearances.min():.1f} mm | "
        f"Vel. pico={np.abs(vel).max():.2f} rad/s | Acel. pico={np.abs(acc).max():.1f} rad/s² | "
        f"q5 máx={np.rad2deg(np.abs(waypoints[:, 4])).max():.0f}°"
    )
    if np.abs(acc).max() > MAX_JOINT_ACC:
        raise RuntimeError("Movimento demasiado brusco. Muda ORGAN_CENTER. Ficheiro não gerado.")
    write_studio_script(np.round(waypoints, 5).tolist(), out_file, DT)
    return clearances, speeds


def main():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for name, out_file, avoid, color in (
        ("Sem desvio", "run_studio_sem_desvio.py", False, "tab:red"),
        ("Com desvio", "run_studio_respiracao.py", True, "tab:blue"),
    ):
        clearances, speeds = report_and_write(name, out_file, avoid)
        t = np.arange(1, len(speeds) + 1) * DT
        ax1.plot(t, clearances, color=color, label=name)
        ax2.plot(t, speeds, color=color, label=name)
    ax1.axhline(0.0, color="k", ls="--", lw=1)
    ax1.set_ylabel("Folga [mm]")
    ax1.set_title("Folga ao órgão virtual (< 0 = tocaria no órgão)")
    ax1.legend()
    ax1.grid(True)
    ax2.set_ylabel("Velocidade da ponta [%]")
    ax2.set_xlabel("Tempo [s]")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig("previsao_studio.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()
