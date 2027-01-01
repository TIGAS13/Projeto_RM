import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    forward_kinematics_chain,
    position_jacobian,
    damped_pinv_and_nullspace,
    limit_nullspace_velocity,
    min_arm_obstacle_clearance,
    build_obs,
    rotation_angle,
)
from lite6_nullspace_env import Lite6NullSpaceEnv


def classical_nullspace_grad(
    q: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
    v_max: float = 1.2,
    d_infl: float = 0.12,
    k_gain: float = 15.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Gradiente numérico repulsivo para afastar os elos da área vital."""
    d0 = min_arm_obstacle_clearance(q, obs_center, obs_radius)
    if d0 >= d_infl:
        return np.zeros(6, dtype=np.float64)

    grad = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        grad[i] = (min_arm_obstacle_clearance(q + dq, obs_center, obs_radius) - d0) / eps

    scale = k_gain * ((d_infl - d0) / d_infl)
    return np.clip(scale * grad, -v_max, v_max)


def rollout(env: Lite6NullSpaceEnv, model: PPO, mode: str, seed: int) -> dict:
    """Executa um episódio completo sem interromper em colisão para comparar trajetórias."""
    if mode == "rl_falso":
        # Copo de outro cenário: é o que a rede vê, mas a folga mede-se ao copo verdadeiro
        env.reset(seed=seed + 5000)
        fake_center, fake_radius = env.obs_center.copy(), env.obs_radius
    env.reset(seed=seed)
    pts_hist = []
    clearances = []
    task_errors = []
    rotations = []
    limit_violated = False

    for k in range(1, env.max_steps + 1):
        t = k * env.dt
        x_des = env.x_start + env.xd_vel * t
        x_cur = forward_kinematics_chain(env.q)[-1]

        J = position_jacobian(env.q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        dq_task = J_pinv @ (env.xd_vel + 15.0 * (x_des - x_cur))

        # Cada controlador escolhe a inclinação da pinça (action) ou empurra as juntas (push)
        action, push = np.zeros(2), np.zeros(6)
        if mode == "gradiente":
            push = classical_nullspace_grad(env.q, env.obs_center, env.obs_radius)
        elif mode == "rl":
            action, _ = model.predict(env._get_obs(), deterministic=True)
        elif mode == "rl_falso":
            obs = build_obs(env.q, env.xd_vel, fake_center, fake_radius, env.R_ref)
            action, _ = model.predict(obs, deterministic=True)

        dq_null = env.null_velocity(action, dq_task, N) + N @ push
        dq = dq_task + limit_nullspace_velocity(env.q, dq_task, dq_null, env.dt)
        env.q = env.q + dq * env.dt
        if np.any(env.q < Q_MIN) or np.any(env.q > Q_MAX):
            limit_violated = True

        pts_hist.append(forward_kinematics_chain(env.q))
        clearances.append(
            min_arm_obstacle_clearance(env.q, env.obs_center, env.obs_radius) * 1000.0
        )
        rotations.append(rotation_angle(env.q, env.R_ref))
        task_errors.append(np.linalg.norm(x_des - x_cur) * 1000.0)

    return {
        "pts": pts_hist,
        "clearance_mm": np.array(clearances),
        "rotation": max(rotations),
        "task_err_mm": np.array(task_errors),
        "obs_center": env.obs_center.copy(),
        "obs_radius": env.obs_radius,
        "x_start": env.x_start.copy(),
        "x_end": env.x_start + env.xd_vel * (env.max_steps * env.dt),
        "dt": env.dt,
        "limit_violated": limit_violated,
    }


def draw_sphere(ax, center: np.ndarray, radius: float):
    u, v = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 12j]
    x = center[0] + radius * np.cos(u) * np.sin(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(v)
    ax.plot_surface(x, y, z, color="red", alpha=0.25, edgecolor="none")


if __name__ == "__main__":
    env = Lite6NullSpaceEnv()
    model = PPO.load("ppo_lite6_nullspace")

    modes = ["sem_null", "gradiente", "rl"]
    labels = {
        "sem_null": "Sem desvio (pinça fixa)",
        "gradiente": "Gradiente clássico",
        "rl": "RL (PPO)",
        "rl_falso": "RL (copo falso)",
    }
    colors = {"sem_null": "tab:red", "gradiente": "tab:orange", "rl": "tab:blue"}

    # 1. Avaliação estatística em 300 episódios aleatórios
    n_episodes = 300
    eval_modes = modes + ["rl_falso"]
    stats = {m: {"collisions": 0, "limits": 0, "min_clear": [], "max_err": [], "rotation": []} for m in eval_modes}
    demo_seed = 0

    for seed in range(n_episodes):
        res_seed = {m: rollout(env, model, m, seed) for m in eval_modes}
        if res_seed["sem_null"]["clearance_mm"].min() < 0 and demo_seed == 0:
            demo_seed = seed
        for m in eval_modes:
            min_c = res_seed[m]["clearance_mm"].min()
            stats[m]["collisions"] += int(min_c < 0.0)
            stats[m]["limits"] += int(res_seed[m]["limit_violated"])
            stats[m]["min_clear"].append(min_c)
            stats[m]["rotation"].append(res_seed[m]["rotation"])
            stats[m]["max_err"].append(res_seed[m]["task_err_mm"].max())

    print(f"\n{'Controlador':<22} | {'Colisões (%)':<14} | {'Viola limites (%)':<17} | {'Folga mín. média [mm]':<22} | {'Rotação máx. da pinça [°]':<25} | {'Erro máx. ponta [mm]'}")
    print("-" * 134)
    for m in eval_modes:
        col_pct = 100.0 * stats[m]["collisions"] / n_episodes
        lim_pct = 100.0 * stats[m]["limits"] / n_episodes
        print(
            f"{labels[m]:<22} | {col_pct:<14.1f} | {lim_pct:<17.1f} | "
            f"{np.mean(stats[m]['min_clear']):<22.2f} | {np.mean(stats[m]['rotation']):<25.1f} | {np.mean(stats[m]['max_err']):.2f}"
        )

    # 2. Visualização detalhada de um cenário ilustrativo
    demo = {m: rollout(env, model, m, demo_seed) for m in modes}
    t_vec = np.arange(1, env.max_steps + 1) * env.dt
    k_crit = int(np.argmin(demo["sem_null"]["clearance_mm"]))

    fig = plt.figure(figsize=(12, 5))

    # Subplot 3D: postura do braço no instante crítico da trajetória
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    draw_sphere(ax3d, demo["rl"]["obs_center"], demo["rl"]["obs_radius"])
    line = np.vstack([demo["rl"]["x_start"], demo["rl"]["x_end"]])
    ax3d.plot(line[:, 0], line[:, 1], line[:, 2], "k--", lw=2, label="Trajetória médica")

    all_pts = []
    for m in modes:
        chain = np.array(demo[m]["pts"][k_crit])
        all_pts.append(chain)
        ax3d.plot(chain[:, 0], chain[:, 1], chain[:, 2], "-o", color=colors[m], lw=2, label=labels[m])

    all_pts = np.vstack(all_pts)
    mid = 0.5 * (all_pts.max(axis=0) + all_pts.min(axis=0))
    half = 0.55 * (all_pts.max(axis=0) - all_pts.min(axis=0)).max()
    ax3d.set_xlim(mid[0] - half, mid[0] + half)
    ax3d.set_ylim(mid[1] - half, mid[1] + half)
    ax3d.set_zlim(max(0.0, mid[2] - half), mid[2] + half)
    ax3d.set_box_aspect([1, 1, 1])
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_title(f"Postura no instante crítico (t={t_vec[k_crit]:.2f} s, seed={demo_seed})")
    ax3d.legend(fontsize=8)

    # Subplot temporal: folga ao obstáculo e erro da ponta
    ax1 = fig.add_subplot(2, 2, 2)
    for m in modes:
        ax1.plot(t_vec, demo[m]["clearance_mm"], color=colors[m], lw=1.6, label=labels[m])
    ax1.axhline(0.0, color="k", ls="--", lw=1)
    ax1.set_ylabel("Folga mín. [mm]")
    ax1.set_title("Distância livre à área vital (<0 = colisão)")
    ax1.grid(True)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(2, 2, 4)
    for m in modes:
        ax2.plot(t_vec, demo[m]["task_err_mm"], color=colors[m], lw=1.6, label=labels[m])
    ax2.set_ylabel("Erro ponta [mm]")
    ax2.set_xlabel("Tempo [s]")
    ax2.set_title("Erro de seguimento na tarefa primária")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()
