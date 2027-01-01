import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

from eval_and_plot import classical_nullspace_grad
from lite6_breathing_env import Lite6BreathingEnv
from lite6_kinematics import rotation_angle

N_EPISODES = 300

CONTROLLERS = {
    "sem_null": "Sem desvio (pinça fixa)",
    "gradiente": "Gradiente clássico",
    "rl": "RL (PPO)",
}


def choose(env: Lite6BreathingEnv, models: dict, mode: str):
    """O que cada controlador pede: inclinação da pinça e empurrão nas juntas (antes do filtro)."""
    action, push = np.zeros(2), np.zeros(6)  # tudo a zero = pinça sempre com a mesma orientação
    if mode == "gradiente":
        push = classical_nullspace_grad(env.q, env.obs_center, env.obs_radius)
    if mode == "rl":
        obs = env._get_obs()[:26]  # esta rede não conhece a velocidade do órgão (o 27.º número)
        action, _ = models[mode].predict(obs, deterministic=True)
    return action, push


def rollout(env: Lite6BreathingEnv, models: dict, mode: str, use_filter: bool, seed: int) -> dict:
    """Um episódio completo, sem parar em colisão. A seed fixa a posição e a respiração do órgão."""
    env.reset(seed=seed)
    steps, rotation = [], []
    while not env.finished:
        action, push = choose(env, models, mode)
        steps.append(env.advance(action, use_filter, push))
        rotation.append(rotation_angle(env.q, env.R_ref))
    return {
        "clearance_mm": np.array([s["clearance"] for s in steps]) * 1000.0,
        "rotation": max(rotation),
        "beta": np.array([s["beta"] for s in steps]),
        "max_err_mm": max(s["task_error"] for s in steps) * 1000.0,
        "limits_ok": all(s["limits_ok"] for s in steps),
        "time": env.t,
        "completed": env.completed,
    }


def main():
    env = Lite6BreathingEnv()
    models = {"rl": PPO.load("ppo_lite6_nullspace")}

    print(f"{'Controlador':<38} | {'Colisões (%)':<12} | {'Concluiu (%)':<12} | "
          f"{'Folga mín. média [mm]':<21} | {'Tempo médio [s]':<15} | {'Rotação máx. da pinça [°]':<25} | Erro máx. [mm]")
    print("-" * 154)
    for mode, name in CONTROLLERS.items():
        for use_filter in (False, True):
            res = [rollout(env, models, mode, use_filter, s) for s in range(N_EPISODES)]
            min_c = np.array([r["clearance_mm"].min() for r in res])
            print(
                f"{name + (' + filtro' if use_filter else ''):<38} | {100 * np.mean(min_c < 0):<12.1f} | "
                f"{100 * np.mean([r['completed'] for r in res]):<12.1f} | {min_c.mean():<21.1f} | "
                f"{np.mean([r['time'] for r in res]):<15.2f} | {np.mean([r['rotation'] for r in res]):<25.1f} | {max(r['max_err_mm'] for r in res):.2f}",
                flush=True,
            )
            if not all(r["limits_ok"] for r in res):
                print("   AVISO: houve limites articulares ultrapassados.")

    # Exemplo: cenário em que o RL colide sem filtro e conclui em segurança com ele
    for seed in range(N_EPISODES):
        without = rollout(env, models, "rl", False, seed)
        if without["clearance_mm"].min() < 0.0:
            with_f = rollout(env, models, "rl", True, seed)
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
