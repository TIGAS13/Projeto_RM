import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from export_for_studio import (
    DELTA_X,
    MAX_JOINT_VEL,
    OBS_RADIUS_EFF,
    Q_BASE,
    RAMP_TIME,
    SPEED_SCALE,
    TRAJ_TIME_VIRTUAL,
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
OUT_FILE = "run_studio_respiracao.py"
DT = 0.01                                    # 100 Hz
MAX_TIME = 60.0                              # Desiste se não acabar neste tempo [s]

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


def simulate():
    """Simula o movimento em tempo real do robô. Devolve ângulos, folga e velocidade da ponta."""
    model = PPO.load(MODEL_PATH)
    q = Q_BASE.copy()
    x_start = end_effector_pos(q)
    xd_vel = DELTA_X / TRAJ_TIME_VIRTUAL
    accel = SPEED_SCALE / RAMP_TIME  # quanto a velocidade pode subir por segundo
    progress, speed, t = 0.0, 0.0, 0.0
    dq_null = np.zeros(6)
    waypoints, clearances, speeds = [q.copy()], [], []

    while progress < TRAJ_TIME_VIRTUAL - 1e-4:
        if t > MAX_TIME:
            raise RuntimeError("A ponta ficou à espera demasiado tempo. Muda ORGAN_CENTER.")
        organ, organ_vel = breathing_obstacle(ORGAN_CENTER, t, AMPLITUDE, BREATH_FREQ)

        # Velocidade da ponta: acelera aos poucos (também depois de esperar) e trava no fim
        remaining = TRAJ_TIME_VIRTUAL - progress
        speed_end = np.sqrt(2.0 * accel * remaining)
        speed = min(SPEED_SCALE, speed + accel * DT, speed_end)
        null_scale = min(SPEED_SCALE, accel * (t + DT), speed_end)

        J = position_jacobian(q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        error = x_start + xd_vel * progress - end_effector_pos(q)
        dq_move = J_pinv @ (xd_vel * speed)
        dq_hold = J_pinv @ (5.0 * error)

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
        if clearance < 0.0:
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


def main():
    waypoints, clearances, speeds = simulate()
    vel = np.diff(waypoints, axis=0) / DT
    acc = np.diff(np.vstack([np.zeros(6), vel, np.zeros(6)]), axis=0) / DT
    print(
        f"Duração={len(vel) * DT:.1f} s | Folga mín={clearances.min():.1f} mm | "
        f"Vel. pico={np.abs(vel).max():.2f} rad/s | Acel. pico={np.abs(acc).max():.1f} rad/s² | "
        f"Tempo com a ponta quase parada={np.sum(speeds[100:-100] < 5) * DT:.1f} s"
    )
    if np.abs(acc).max() > MAX_JOINT_ACC:
        raise RuntimeError("Movimento demasiado brusco. Muda ORGAN_CENTER. Ficheiro não gerado.")
    write_studio_script(np.round(waypoints, 5).tolist(), OUT_FILE, DT)

    t = np.arange(1, len(speeds) + 1) * DT
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.plot(t, clearances)
    ax1.axhline(0.0, color="k", ls="--", lw=1)
    ax1.set_ylabel("Folga [mm]")
    ax1.grid(True)
    ax2.plot(t, speeds)
    ax2.set_ylabel("Velocidade da ponta [%]")
    ax2.set_xlabel("Tempo [s]")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig("previsao_studio.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()