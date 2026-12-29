import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from eval_and_plot import classical_nullspace_grad
from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    build_obs,
    damped_pinv_and_nullspace,
    end_effector_pos,
    limit_nullspace_velocity,
    min_arm_obstacle_clearance,
    position_jacobian,
)
from lite6_nullspace_env import Lite6NullSpaceEnv
from safety_filter import breathing_obstacle, safety_filter

AMPLITUDE = 0.010      # O órgão sobe e desce 10 mm em torno do centro [m]
BREATH_FREQ = 0.25     # 15 respirações por minuto [Hz]
MAX_TIME = 12.0        # Tempo máximo para acabar a trajetória de 4 s [s]
N_EPISODES = 300

CONTROLLERS = {"sem_null": "Sem espaço nulo", "gradiente": "Gradiente clássico", "rl": "RL (PPO)"}


def rollout(env: Lite6NullSpaceEnv, model: PPO, mode: str, use_filter: bool, seed: int) -> dict:
    """Um episódio com o órgão a respirar. Mede a folga ao órgão na posição real em cada instante."""
    env.reset(seed=seed)
    q = env.q.copy()
    center0, radius, dt = env.obs_center.copy(), env.obs_radius, env.dt
    path_time = env.max_steps * dt
    progress = 0.0  # tempo da trajetória já percorrido (para quando a ponta espera)
    t = 0.0
    clearances, betas, errors = [], [], []
    limits_ok = True

    while progress < path_time - 1e-9 and t < MAX_TIME - 1e-9:
        obs_center, obs_vel = breathing_obstacle(center0, t, AMPLITUDE, BREATH_FREQ)
        J = position_jacobian(q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        error = env.x_start + env.xd_vel * progress - end_effector_pos(q)
        dq_move = J_pinv @ env.xd_vel          # avançar na linha
        dq_hold = J_pinv @ (15.0 * error)      # corrigir o erro da ponta

        if mode == "sem_null":
            dq_raw = np.zeros(6)
        elif mode == "gradiente":
            dq_raw = classical_nullspace_grad(q, obs_center, radius, env.v_max)
        else:
            action, _ = model.predict(build_obs(q, env.xd_vel, obs_center, radius), deterministic=True)
            dq_raw = np.clip(action, -1.0, 1.0) * env.v_max

        beta = 1.0
        if use_filter:
            dq_null, beta = safety_filter(
                q, dq_move, dq_hold, N @ dq_raw, N, obs_center, obs_vel, radius, dt
            )
        else:
            dq_null = limit_nullspace_velocity(q, dq_move + dq_hold, N @ dq_raw, dt)

        q = q + (beta * dq_move + dq_hold + dq_null) * dt
        progress += beta * dt
        t += dt
        limits_ok = limits_ok and np.all(q >= Q_MIN) and np.all(q <= Q_MAX)

        obs_now, _ = breathing_obstacle(center0, t, AMPLITUDE, BREATH_FREQ)
        clearances.append(min_arm_obstacle_clearance(q, obs_now, radius) * 1000.0)
        errors.append(np.linalg.norm(error) * 1000.0)
        betas.append(beta)

    return {
        "clearance_mm": np.array(clearances),
        "beta": np.array(betas),
        "max_err_mm": max(errors),
        "time": t,
        "limits_ok": limits_ok,
        "completed": progress >= path_time - 1e-9,
    }


def main():
    env = Lite6NullSpaceEnv()
    model = PPO.load("ppo_lite6_nullspace")

    print(f"{'Controlador':<30} | {'Colisões (%)':<12} | {'Concluiu (%)':<12} | "
          f"{'Folga mín. média [mm]':<21} | {'Tempo médio [s]':<15} | Erro máx. [mm]")
    print("-" * 118)
    for mode, name in CONTROLLERS.items():
        for use_filter in (False, True):
            res = [rollout(env, model, mode, use_filter, s) for s in range(N_EPISODES)]
            min_c = np.array([r["clearance_mm"].min() for r in res])
            done = [r["completed"] for r in res]
            print(
                f"{name + (' + filtro' if use_filter else ''):<30} | {100 * np.mean(min_c < 0):<12.1f} | "
                f"{100 * np.mean(done):<12.1f} | {min_c.mean():<21.1f} | "
                f"{np.mean([r['time'] for r in res]):<15.2f} | {max(r['max_err_mm'] for r in res):.2f}",
                flush=True,
            )
            if not all(r["limits_ok"] for r in res):
                print("   AVISO: houve limites articulares ultrapassados.")

    # Exemplo: cenário em que o RL colide sem filtro e conclui em segurança com ele
    for seed in range(N_EPISODES):
        without = rollout(env, model, "rl", False, seed)
        if without["clearance_mm"].min() < 0.0:
            with_f = rollout(env, model, "rl", True, seed)
            if with_f["completed"] and with_f["clearance_mm"].min() > 0.0 and with_f["beta"].min() < 0.5:
                break
    else:
        print("Nenhum cenário ilustrativo encontrado.")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for r, label, color in ((without, "RL sem filtro", "tab:red"), (with_f, "RL + filtro", "tab:blue")):
        ax1.plot(np.arange(1, len(r["beta"]) + 1) * env.dt, r["clearance_mm"], color=color, label=label)
    ax1.axhline(0.0, color="k", ls="--", lw=1)
    ax1.set_ylabel("Folga [mm]")
    ax1.set_title(f"Órgão a respirar (seed={seed}): folga < 0 é colisão")
    ax1.grid(True)
    ax1.legend()
    ax2.plot(np.arange(1, len(with_f["beta"]) + 1) * env.dt, 100 * with_f["beta"], color="tab:blue")
    ax2.set_ylabel("Velocidade da ponta [%]")
    ax2.set_xlabel("Tempo [s]")
    ax2.set_title("A ponta abranda ou espera quando não é seguro avançar")
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig("respiracao_filtro.png", dpi=130)
    plt.show()


if __name__ == "__main__":
    main()