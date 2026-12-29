import numpy as np
from stable_baselines3 import PPO

from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    forward_kinematics_chain,
    end_effector_pos,
    position_jacobian,
    damped_pinv_and_nullspace,
    min_arm_obstacle_clearance,
)

# ================= CONFIGURAÇÃO =================
MODE = "rl"                        # "rl" | "gradiente" | "sem_null"
MODEL_PATH = "ppo_lite6_nullspace" # Ficheiro .zip (sem extensão) na pasta Projeto
OBS_CENTER = None                  # Ex.: [0.09, 0.09, 0.45] em metros, ou None para teste automático
OUT_FILE = f"run_studio_{MODE}.py"
ROBOT_IP_STUDIO = "192.168.1.176"  # Confirmar se os exemplos do UFactory Studio usam "127.0.0.1" ou este IP

# Parâmetros da tarefa (mantidos na zona de treino do PPO)
Q_BASE = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)
DELTA_X = np.array([0.0, 0.18, 0.0], dtype=np.float64)  # 18 cm ao longo de +Y
TRAJ_TIME_VIRTUAL = 4.0            # Duração usada no treino (200 * 0.02 s)
SPEED_SCALE = 0.40                 # 40% da velocidade de treino (~10 s reais)
DT = 0.04                          # 25 Hz

# Parâmetros do obstáculo ("copo") e margens de segurança [m]
CUP_PHYSICAL_RADIUS = 0.04         # Raio real do copo
ARM_SAFETY_MARGIN = 0.03           # Meia espessura aproximada do braço + folga extra
OBS_RADIUS_EFF = CUP_PHYSICAL_RADIUS + ARM_SAFETY_MARGIN

# Travões de segurança
V_MAX_NULL = 1.2                   # Mesmo limite do treino (antes de SPEED_SCALE)
MAX_JOINT_VEL = 0.50               # Limite máximo de velocidade articular [rad/s]
Z_MIN_TABLE = 0.05                 # Altura mínima permitida para a ponta [m]
# ================================================


def build_obs(
    q: np.ndarray,
    xd_vel_nominal: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
) -> np.ndarray:
    """Constrói o vetor de 20 floats idêntico ao Lite6NullSpaceEnv._get_obs()."""
    pts = forward_kinematics_chain(q)
    ee = pts[-1]
    elbow = pts[3]
    J = position_jacobian(q)
    manip = float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))
    clearance = min_arm_obstacle_clearance(q, obs_center, obs_radius)

    return np.concatenate([
        q,
        ee,
        xd_vel_nominal,
        elbow,
        obs_center - elbow,
        np.array([clearance, manip]),
    ]).astype(np.float32)


def classical_nullspace_grad(
    q: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
    v_max: float = V_MAX_NULL,
    d_infl: float = 0.12,
    k_gain: float = 15.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Baseline clássica (gradiente repulsivo no espaço nulo)."""
    d0 = min_arm_obstacle_clearance(q, obs_center, obs_radius)
    if d0 >= d_infl:
        return np.zeros(6, dtype=np.float64)

    grad = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        grad[i] = (min_arm_obstacle_clearance(q + dq, obs_center, obs_radius) - d0) / eps

    return np.clip(k_gain * ((d_infl - d0) / d_infl) * grad, -v_max, v_max)


def scale_velocity_preserving_dir(dq: np.ndarray, max_vel: float) -> np.ndarray:
    """Limita a velocidade articular mantendo a direção exata (preserva J*N = 0)."""
    peak = float(np.max(np.abs(dq)))
    if peak > max_vel and peak > 1e-9:
        return dq * (max_vel / peak)
    return dq


def _respects_soft_limits(q_prev: np.ndarray, q_next: np.ndarray, margin: float) -> bool:
    """Permite afastar-se do limite, mas impede aproximar-se mais dentro da margem suave."""
    for i in range(6):
        if q_next[i] < Q_MIN[i] + margin and q_next[i] < q_prev[i]:
            return False
        if q_next[i] > Q_MAX[i] - margin and q_next[i] > q_prev[i]:
            return False
    return True


def _format_limit_violation(q: np.ndarray) -> str:
    msgs = []
    for i in range(6):
        if q[i] < Q_MIN[i] or q[i] > Q_MAX[i]:
            msgs.append(
                f"q{i + 1}={np.rad2deg(q[i]):.1f}° fora de "
                f"[{np.rad2deg(Q_MIN[i]):.1f}°, {np.rad2deg(Q_MAX[i]):.1f}°]"
            )
    return ", ".join(msgs)


def generate_waypoints() -> list[list[float]]:
    model = PPO.load(MODEL_PATH) if MODE == "rl" else None
    q_cmd = Q_BASE.copy()
    pts_init = forward_kinematics_chain(q_cmd)
    x_start = pts_init[-1].copy()
    xd_vel_nominal = DELTA_X / TRAJ_TIME_VIRTUAL
    limit_margin = np.deg2rad(5.0)

    if OBS_CENTER is not None:
        obs_center = np.array(OBS_CENTER, dtype=np.float64)
    else:
        obs_center = pts_init[3] + 0.5 * DELTA_X + np.array([0.02, 0.0, 0.02])

    clear_init = min_arm_obstacle_clearance(q_cmd, obs_center, OBS_RADIUS_EFF)
    if clear_init < 0.0:
        raise RuntimeError(f"Postura inicial colide com o obstáculo ({clear_init * 1000:.1f} mm)!")

    n_steps = int(round(TRAJ_TIME_VIRTUAL / (SPEED_SCALE * DT)))
    waypoints = [np.round(q_cmd, 5).tolist()]
    min_clear_mm = clear_init * 1000.0
    max_err_mm = 0.0
    max_jvel = 0.0
    clamped_steps = 0

    for k in range(1, n_steps + 1):
        t_virt = k * SPEED_SCALE * DT
        x_des = x_start + xd_vel_nominal * t_virt
        x_cur = end_effector_pos(q_cmd)

        J = position_jacobian(q_cmd)
        J_pinv, N = damped_pinv_and_nullspace(J)
        dq_task_virt = J_pinv @ (xd_vel_nominal + 15.0 * (x_des - x_cur))

        if MODE == "sem_null":
            dq_null_virt = np.zeros(6)
        elif MODE == "gradiente":
            dq_null_virt = classical_nullspace_grad(q_cmd, obs_center, OBS_RADIUS_EFF)
        elif MODE == "rl":
            obs = build_obs(q_cmd, xd_vel_nominal, obs_center, OBS_RADIUS_EFF)
            action, _ = model.predict(obs, deterministic=True)
            dq_null_virt = np.clip(action, -1.0, 1.0) * V_MAX_NULL
        else:
            raise ValueError(f"MODE inválido: {MODE}")

        dq_null_proj = N @ dq_null_virt

        def step_with_alpha(alpha: float) -> tuple[np.ndarray, np.ndarray]:
            dq_c = scale_velocity_preserving_dir(
                SPEED_SCALE * (dq_task_virt + alpha * dq_null_proj),
                MAX_JOINT_VEL,
            )
            return q_cmd + dq_c * DT, dq_c

        q_next, dq_cmd = step_with_alpha(1.0)

        # Se empurrar uma junta para dentro da margem de segurança, atenua apenas o espaço nulo
        if not _respects_soft_limits(q_cmd, q_next, limit_margin):
            clamped_steps += 1
            q_task_only, dq_task_only = step_with_alpha(0.0)
            if not _respects_soft_limits(q_cmd, q_task_only, limit_margin):
                q_next, dq_cmd = q_task_only, dq_task_only
            else:
                lo, hi = 0.0, 1.0
                best_q, best_dq = q_task_only, dq_task_only
                for _ in range(12):
                    mid = 0.5 * (lo + hi)
                    qm, dqm = step_with_alpha(mid)
                    if _respects_soft_limits(q_cmd, qm, limit_margin):
                        best_q, best_dq = qm, dqm
                        lo = mid
                    else:
                        hi = mid
                q_next, dq_cmd = best_q, best_dq

        if np.any(q_next < Q_MIN) or np.any(q_next > Q_MAX):
            raise RuntimeError(f"Passo {k}: limite rígido excedido -> {_format_limit_violation(q_next)}")

        x_next = end_effector_pos(q_next)
        if x_next[2] < Z_MIN_TABLE:
            raise RuntimeError(f"Passo {k}: ponta abaixo de Z_MIN_TABLE ({x_next[2]:.3f} m)!")

        clear_mm = min_arm_obstacle_clearance(q_next, obs_center, OBS_RADIUS_EFF) * 1000.0
        min_clear_mm = min(min_clear_mm, clear_mm)
        max_err_mm = max(max_err_mm, float(np.linalg.norm(x_des - x_cur) * 1000.0))
        max_jvel = max(max_jvel, float(np.max(np.abs(dq_cmd))))

        q_cmd = q_next
        waypoints.append(np.round(q_cmd, 5).tolist())

    print(
        f"Modo={MODE} | Waypoints={len(waypoints)} (~{(len(waypoints) - 1) * DT:.1f} s) | "
        f"Folga mín={min_clear_mm:.1f} mm | Erro máx ponta={max_err_mm:.2f} mm | "
        f"Vel. pico={max_jvel:.3f} rad/s | Passos limitados={clamped_steps} | "
        f"Obstáculo={np.round(obs_center, 3)} m"
    )
    return waypoints


def write_studio_script(waypoints: list[list[float]]) -> None:
    lines = [
        "import time",
        "from xarm.wrapper import XArmAPI",
        "",
        f'ROBOT_IP = "{ROBOT_IP_STUDIO}"  # Confirmar IP nos exemplos do UFactory Studio',
        f"DT = {DT}",
        "WAYPOINTS = [",
    ]
    for w in waypoints:
        lines.append(f"    {w},")
    lines += [
        "]",
        "",
        "",
        "def main():",
        "    arm = XArmAPI(ROBOT_IP)",
        "    try:",
        "        arm.motion_enable(enable=True)",
        "        # 1. Ir lentamente para a postura inicial (modo posição)",
        "        arm.set_mode(0)",
        "        arm.set_state(0)",
        "        time.sleep(0.2)",
        "        ret = arm.set_servo_angle(angle=WAYPOINTS[0], speed=0.25, is_radian=True, wait=True)",
        "        if ret != 0:",
        '            raise RuntimeError(f"Erro ao ir para início: ret={ret}")',
        "",
        "        # 2. Executar trajetória pré-calculada em modo servo",
        "        arm.set_mode(1)",
        "        arm.set_state(0)",
        "        time.sleep(0.2)",
        "        for k, q in enumerate(WAYPOINTS[1:], start=1):",
        "            t0 = time.perf_counter()",
        "            ret = arm.set_servo_angle_j(angles=q, is_radian=True)",
        "            if ret != 0:",
        '                raise RuntimeError(f"Erro no passo {k}: ret={ret}")',
        "            elapsed = time.perf_counter() - t0",
        "            if elapsed < DT:",
        "                time.sleep(DT - elapsed)",
        '        print("Trajetória concluída com sucesso!")',
        "    finally:",
        "        try:",
        "            arm.set_state(4)",
        "        except Exception:",
        "            pass",
        "        arm.disconnect()",
        "",
        "",
        'if __name__ == "__main__":',
        "    main()",
        "",
    ]
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Ficheiro gerado: {OUT_FILE}")


if __name__ == "__main__":
    wps = generate_waypoints()
    write_studio_script(wps)