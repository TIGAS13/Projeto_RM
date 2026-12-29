import time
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
ROBOT_IP = "192.168.1.176"          # Substituir pelo IP real do Lite 6 no laboratório
MODEL_PATH = "ppo_lite6_nullspace"  # Ficheiro .zip (sem extensão) na pasta Projeto

DRY_RUN = False                      # True = apenas simula no PC | False = move o robô real
MODE = "rl"                         # "rl" | "gradiente" | "sem_null"
USE_MANUAL_CUP_REG = False          # True = regista o copo tocando-lhe em modo manual (só com DRY_RUN=False)

# Parâmetros da trajetória (devem manter-se próximos da zona de treino do PPO)
Q_BASE = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)
DELTA_X = np.array([0.0, 0.18, 0.0], dtype=np.float64)  # 18 cm ao longo de +Y
TRAJ_TIME_VIRTUAL = 4.0             # Duração usada no treino (200 * 0.02 s)
SPEED_SCALE = 0.40                  # 40% da velocidade de treino (~10 s no robô real)
DT = 0.04                           # 25 Hz (taxa moderada, mais estável para Wi-Fi)

# Parâmetros do obstáculo ("copo") e margens de segurança [m]
CUP_PHYSICAL_RADIUS = 0.04          # Raio real do copo
ARM_SAFETY_MARGIN = 0.03            # Meia espessura aproximada do braço + folga extra
OBS_RADIUS_EFF = CUP_PHYSICAL_RADIUS + ARM_SAFETY_MARGIN
OBS_CENTER_FIXED = None             # Se None no DRY_RUN, coloca perto do percurso do cotovelo

# Travões de segurança
V_MAX_NULL = 1.2                    # Mesmo limite usado no treino (antes de SPEED_SCALE)
MAX_JOINT_VEL = 0.50                # Limite absoluto de velocidade articular enviada [rad/s]
Z_MIN_TABLE = 0.05                  # Altura mínima permitida para a ponta [m]
MAX_FK_DIFF_MM = 5.0                # Diferença máxima tolerada entre MDH e SDK [mm]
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


def connect_and_validate_robot(ip: str):
    """Liga ao Lite 6, verifica erros e confirma se o MDH coincide com o SDK."""
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(ip)
    err_warn = arm.get_err_warn_code()
    print(f"Ligado a {ip} | estado={arm.state} | err/warn={err_warn}")
    if err_warn[0] != 0 or err_warn[1][0] != 0:
        arm.disconnect()
        raise RuntimeError(f"Robô com erro ativo ({err_warn}). Limpa o erro antes de correr.")

    code_q, q_raw = arm.get_servo_angle(is_radian=True)
    code_p, p_raw = arm.get_position(is_radian=True)
    if code_q != 0 or code_p != 0:
        arm.disconnect()
        raise RuntimeError(f"Falha ao ler estado do robô: code_q={code_q}, code_p={code_p}")

    q_cur = np.array(q_raw[:6], dtype=np.float64)
    p_sdk_m = np.array(p_raw[:3], dtype=np.float64) / 1000.0
    p_mdh_m = end_effector_pos(q_cur)
    diff_mm = float(np.linalg.norm(p_sdk_m - p_mdh_m) * 1000.0)
    print(f"Validação cinemática: diferença MDH vs SDK = {diff_mm:.2f} mm")

    if diff_mm > MAX_FK_DIFF_MM:
        arm.disconnect()
        raise RuntimeError(
            f"Diferença cinemática demasiado alta ({diff_mm:.2f} mm). "
            "Ajusta a tabela MDH em lite6_kinematics.py antes de mover o robô."
        )

    dist_base = float(np.max(np.abs(q_cur - Q_BASE)))
    if dist_base > np.deg2rad(20.0):
        print(
            f"AVISO: postura atual afasta-se {np.rad2deg(dist_base):.1f}° de Q_BASE. "
            "O agente RL foi treinado perto de Q_BASE."
        )

    return arm, q_cur


def register_cup_position(arm) -> np.ndarray:
    """Registo pré-operatório: utilizador toca no centro/topo do copo com a ponta."""
    input(
        "\n[Registo do copo] Move manualmente o Lite 6 (modo free-drive) até a ponta "
        "tocar no centro/topo do copo e prime Enter..."
    )
    code_p, p_raw = arm.get_position(is_radian=True)
    if code_p != 0:
        raise RuntimeError(f"Erro ao ler posição do copo: code_p={code_p}")
    center = np.array(p_raw[:3], dtype=np.float64) / 1000.0
    print(f"Copo registado em [m]: {np.round(center, 4)}")
    input("Afasta o copo no 1.º teste ou leva o braço para perto de Q_BASE e prime Enter...")
    return center


def main():
    model = PPO.load(MODEL_PATH) if MODE == "rl" else None
    arm = None

    try:
        if DRY_RUN:
            print("=== MODO DRY_RUN (Simulação local — nenhum movimento físico) ===")
            q_cur = Q_BASE.copy()
        else:
            print("=== MODO REAL (UFactory Lite 6) ===")
            arm, q_cur = connect_and_validate_robot(ROBOT_IP)

        # Posição do obstáculo
        pts_init = forward_kinematics_chain(q_cur)
        x_start = pts_init[-1].copy()
        xd_vel_nominal = DELTA_X / TRAJ_TIME_VIRTUAL

        if not DRY_RUN and USE_MANUAL_CUP_REG:
            obs_center = register_cup_position(arm)
            code_q, q_raw = arm.get_servo_angle(is_radian=True)
            if code_q != 0:
                raise RuntimeError(f"Erro ao reler juntas após registo: {code_q}")
            q_cur = np.array(q_raw[:6], dtype=np.float64)
            pts_init = forward_kinematics_chain(q_cur)
            x_start = pts_init[-1].copy()
        elif OBS_CENTER_FIXED is not None:
            obs_center = np.array(OBS_CENTER_FIXED, dtype=np.float64)
        else:
            # Posição de teste idêntica ao ambiente de treino (perto do percurso do cotovelo)
            obs_center = pts_init[3] + 0.5 * DELTA_X + np.array([0.02, 0.0, 0.02])

        clear_init = min_arm_obstacle_clearance(q_cur, obs_center, OBS_RADIUS_EFF)
        print(
            f"Modo={MODE} | SPEED_SCALE={SPEED_SCALE} | dt={DT}s | "
            f"Folga inicial={clear_init*1000:.1f} mm | Obstáculo={np.round(obs_center, 3)} m "
            f"(raio efetivo={OBS_RADIUS_EFF*1000:.0f} mm)"
        )
        if clear_init < 0.0:
            raise RuntimeError("A postura inicial já colide com a esfera efetiva do obstáculo!")

        n_steps = int(round(TRAJ_TIME_VIRTUAL / (SPEED_SCALE * DT)))
        print(f"Trajetória: {n_steps} passos (~{n_steps * DT:.1f} s reais)")

        if not DRY_RUN:
            input(
                "\nATENÇÃO: Mantém a mão junto ao botão de emergência. "
                "Prime Enter para iniciar (Ctrl+C para cancelar)..."
            )
            # Confirmar na documentação/exemplos do xArm-Python-SDK do laboratório (versão 1.18.16)
            # se o firmware do Lite 6 usa exatamente esta sequência para streaming articular:
            arm.motion_enable(enable=True)
            arm.set_mode(1)   # modo servo motion (streaming de ângulos)
            arm.set_state(0)  # pronto para movimento
            time.sleep(0.2)

        q_cmd = q_cur.copy()
        min_clearance_mm = float("inf")
        max_task_err_mm = 0.0
        max_jvel = 0.0
        min_z = float("inf")

        for k in range(1, n_steps + 1):
            t_loop = time.perf_counter()

            if not DRY_RUN:
                err_warn = arm.get_err_warn_code()
                if err_warn[0] != 0 or err_warn[1][0] != 0 or arm.state != 0:
                    raise RuntimeError(f"Paragem por estado/erro do robô: state={arm.state}, err={err_warn}")
                # No modo servo usa-se q_cmd como estado planeado contínuo para evitar atrasos/jitter de rede
                q_eval = q_cmd
            else:
                q_eval = q_cmd

            t_virt = k * SPEED_SCALE * DT
            x_des = x_start + xd_vel_nominal * t_virt
            x_cur = end_effector_pos(q_eval)

            J = position_jacobian(q_eval)
            J_pinv, N = damped_pinv_and_nullspace(J)
            dq_task_virt = J_pinv @ (xd_vel_nominal + 15.0 * (x_des - x_cur))

            if MODE == "sem_null":
                dq_null_virt = np.zeros(6)
            elif MODE == "gradiente":
                dq_null_virt = classical_nullspace_grad(q_eval, obs_center, OBS_RADIUS_EFF)
            elif MODE == "rl":
                obs = build_obs(q_eval, xd_vel_nominal, obs_center, OBS_RADIUS_EFF)
                action, _ = model.predict(obs, deterministic=True)
                dq_null_virt = np.clip(action, -1.0, 1.0) * V_MAX_NULL
            else:
                raise ValueError(f"MODE inválido: {MODE}")

            dq_cmd = scale_velocity_preserving_dir(
                SPEED_SCALE * (dq_task_virt + N @ dq_null_virt),
                MAX_JOINT_VEL,
            )
            q_next = q_cmd + dq_cmd * DT

            # Verificações de segurança antes de aplicar o passo
            if np.any(q_next < Q_MIN) or np.any(q_next > Q_MAX):
                raise RuntimeError("ABORTADO: comando atingiria limite articular.")

            x_next = end_effector_pos(q_next)
            if x_next[2] < Z_MIN_TABLE:
                raise RuntimeError(f"ABORTADO: ponta abaixo da altura mínima (z={x_next[2]:.3f} m).")

            clear_mm = min_arm_obstacle_clearance(q_next, obs_center, OBS_RADIUS_EFF) * 1000.0
            if not DRY_RUN and clear_mm < 0.0:
                raise RuntimeError(f"ABORTADO: folga efetiva negativa ({clear_mm:.1f} mm).")

            err_mm = float(np.linalg.norm(x_des - x_cur) * 1000.0)
            min_clearance_mm = min(min_clearance_mm, clear_mm)
            max_task_err_mm = max(max_task_err_mm, err_mm)
            max_jvel = max(max_jvel, float(np.max(np.abs(dq_cmd))))
            min_z = min(min_z, float(x_next[2]))

            q_cmd = q_next

            if not DRY_RUN:
                ret = arm.set_servo_angle_j(angles=q_cmd.tolist(), is_radian=True)
                if ret != 0:
                    raise RuntimeError(f"Erro em set_servo_angle_j: ret={ret}")

            elapsed = time.perf_counter() - t_loop
            if elapsed < DT:
                time.sleep(DT - elapsed)
            elif not DRY_RUN:
                print(f"AVISO passo {k}: latência {elapsed*1000:.1f} ms excedeu DT={DT*1000:.0f} ms")

        print("\n=== RESUMO DA EXECUÇÃO ===")
        print(f"Folga mínima:           {min_clearance_mm:.2f} mm")
        print(f"Erro máximo ponta:      {max_task_err_mm:.2f} mm")
        print(f"Vel. articular pico:    {max_jvel:.3f} rad/s (limite: {MAX_JOINT_VEL:.3f})")
        print(f"Altura mínima (Z):      {min_z*1000:.1f} mm (limite: {Z_MIN_TABLE*1000:.1f} mm)")

    except KeyboardInterrupt:
        print("\nExecução interrompida pelo utilizador (Ctrl+C).")
    finally:
        if arm is not None:
            try:
                arm.set_state(4)  # pausa/paragem de segurança
            except Exception:
                pass
            arm.disconnect()
            print("Ligação ao Lite 6 terminada.")


if __name__ == "__main__":
    main()