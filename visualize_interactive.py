import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from stable_baselines3 import PPO

from lite6_kinematics import (
    mdh_transform,
    position_jacobian,
    damped_pinv_and_nullspace,
    min_arm_obstacle_clearance,
)
from lite6_nullspace_env import Lite6NullSpaceEnv

# Mesma tabela MDH nominal de lite6_kinematics.py: (a, alpha, d, theta_offset)
DH_PARAMS = [
    (0.0,    0.0,        0.2433, 0.0),
    (0.0,   -np.pi / 2,  0.0,   -np.pi / 2),
    (0.200,  np.pi,      0.0,   -np.pi / 2),
    (0.087,  np.pi / 2,  0.2276, 0.0),
    (0.0,    np.pi / 2,  0.0,    0.0),
    (0.0,   -np.pi / 2,  0.0615, 0.0),
]

JOINT_COLORS = ["tab:blue", "tab:cyan", "tab:green", "tab:olive", "tab:purple", "tab:pink"]


def forward_kinematics_full(q: np.ndarray):
    """Devolve origens das 6 juntas, seus eixos Z unitários e polilinha com o canto em L."""
    T = np.eye(4)
    j_origins = []
    j_z_axes = []
    render_pts = [T[:3, 3].copy()]  # Base

    for i, (a, alpha, d, offset) in enumerate(DH_PARAMS):
        if i == 3:
            # Canto em L do cotovelo (deslocamento a=0.087 m antes de d4=0.2276 m)
            corner = (T @ np.array([a, 0.0, 0.0, 1.0]))[:3]
            render_pts.append(corner)
        T = T @ mdh_transform(a, alpha, d, q[i] + offset)
        j_origins.append(T[:3, 3].copy())
        j_z_axes.append(T[:3, 2].copy())
        if i in (0, 2, 3, 5):  # omite duplicados coincidentes apenas na polilinha
            render_pts.append(T[:3, 3].copy())

    return np.array(j_origins), np.array(j_z_axes), np.array(render_pts)


def classical_nullspace_grad(
    q: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
    v_max: float,
    d_infl: float = 0.12,
    k_gain: float = 15.0,
    eps: float = 1e-4,
) -> np.ndarray:
    d0 = min_arm_obstacle_clearance(q, obs_center, obs_radius)
    if d0 >= d_infl:
        return np.zeros(6, dtype=np.float64)
    grad = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        grad[i] = (min_arm_obstacle_clearance(q + dq, obs_center, obs_radius) - d0) / eps
    return np.clip(k_gain * ((d_infl - d0) / d_infl) * grad, -v_max, v_max)


def rollout(env: Lite6NullSpaceEnv, model: PPO, mode: str, seed: int) -> dict:
    env.reset(seed=seed)
    qs, r_pts, j_orig, j_z, clearances, errs = [], [], [], [], [], []

    for k in range(1, env.max_steps + 1):
        t = k * env.dt
        x_des = env.x_start + env.xd_vel * t
        _, _, cur_poly = forward_kinematics_full(env.q)
        x_cur = cur_poly[-1]

        J = position_jacobian(env.q)
        J_pinv, N = damped_pinv_and_nullspace(J)
        dq_task = J_pinv @ (env.xd_vel + 15.0 * (x_des - x_cur))

        if mode == "sem_null":
            dq_null = np.zeros(6)
        elif mode == "gradiente":
            dq_null = classical_nullspace_grad(env.q, env.obs_center, env.obs_radius, env.v_max)
        else:
            action, _ = model.predict(env._get_obs(), deterministic=True)
            dq_null = np.clip(action, -1.0, 1.0) * env.v_max

        env.q = env.q + (dq_task + N @ dq_null) * env.dt

        jo, jz, rp = forward_kinematics_full(env.q)
        qs.append(env.q.copy())
        j_orig.append(jo)
        j_z.append(jz)
        r_pts.append(rp)
        clearances.append(min_arm_obstacle_clearance(env.q, env.obs_center, env.obs_radius) * 1000.0)
        errs.append(np.linalg.norm(x_des - x_cur) * 1000.0)

    return {
        "qs": np.array(qs),
        "j_orig": np.array(j_orig),
        "j_z": np.array(j_z),
        "r_pts": np.array(r_pts),
        "clearance_mm": np.array(clearances),
        "task_err_mm": np.array(errs),
        "obs_center": env.obs_center.copy(),
        "obs_radius": env.obs_radius,
        "x_start": env.x_start.copy(),
        "x_end": env.x_start + env.xd_vel * (env.max_steps * env.dt),
    }


def draw_sphere(ax, center: np.ndarray, radius: float):
    u, v = np.mgrid[0 : 2 * np.pi : 24j, 0 : np.pi : 12j]
    x = center[0] + radius * np.cos(u) * np.sin(v)
    y = center[1] + radius * np.sin(u) * np.sin(v)
    z = center[2] + radius * np.cos(v)
    return ax.plot_surface(x, y, z, color="red", alpha=0.25, edgecolor="none")


def find_interesting_seed(env: Lite6NullSpaceEnv, model: PPO, start_seed: int = 0) -> int:
    """Procura o primeiro cenário em que o controlador sem espaço nulo colide."""
    for s in range(start_seed, start_seed + 60):
        res = rollout(env, model, "sem_null", s)
        if res["clearance_mm"].min() < 0.0:
            return s
    return start_seed


def main():
    env = Lite6NullSpaceEnv()
    model = PPO.load("ppo_lite6_nullspace")
    modes = ["sem_null", "gradiente", "rl"]
    labels = {"sem_null": "Sem espaço nulo", "gradiente": "Gradiente clássico", "rl": "RL (PPO)"}
    colors = {"sem_null": "tab:red", "gradiente": "tab:orange", "rl": "tab:blue"}
    t_vec = np.arange(1, env.max_steps + 1) * env.dt
    axis_len = 0.065

    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1.0])
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.14, wspace=0.22, hspace=0.45)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_clear = fig.add_subplot(gs[0, 1])
    ax_err = fig.add_subplot(gs[1, 1])
    ax_q = fig.add_subplot(gs[2, 1])

    # Linhas persistentes dos 3 braços (mantêm o ângulo da câmara ao rodar com o rato)
    arm_lines = {
        "sem_null": ax3d.plot([], [], [], "--o", color=colors["sem_null"], lw=1.6, alpha=0.65, ms=4, label=labels["sem_null"])[0],
        "gradiente": ax3d.plot([], [], [], "-.o", color=colors["gradiente"], lw=1.6, alpha=0.75, ms=4, label=labels["gradiente"])[0],
        "rl": ax3d.plot([], [], [], "-o", color=colors["rl"], lw=3.0, ms=6, label=labels["rl"])[0],
    }
    task_line = ax3d.plot([], [], [], "k--", lw=2.0, label="Trajetória médica")[0]

    # Vetores dos 6 eixos de rotação (Z1..Z6) do braço RL
    z_axis_lines = [
        ax3d.plot([], [], [], "-", color=JOINT_COLORS[i], lw=2.5, label=f"Eixo Z{i+1}")[0]
        for i in range(6)
    ]

    # Etiquetas 3D sobre os pontos físicos do braço RL
    txt_j12 = ax3d.text(0, 0, 0, "J1/J2", fontsize=8, fontweight="bold")
    txt_j3 = ax3d.text(0, 0, 0, "J3", fontsize=8, fontweight="bold")
    txt_j45 = ax3d.text(0, 0, 0, "J4/J5", fontsize=8, fontweight="bold")
    txt_j6 = ax3d.text(0, 0, 0, "J6/TCP", fontsize=8, fontweight="bold")

    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.legend(loc="upper left", fontsize=7, ncol=2)

    state = {
        "seed": find_interesting_seed(env, model, 0),
        "frame": 0,
        "playing": True,
        "updating": False,
        "data": None,
        "sphere": None,
        "cursors": [],
    }

    def update_frame(k: int):
        data = state["data"]
        for m in modes:
            pts = data[m]["r_pts"][k]
            arm_lines[m].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

        jo = data["rl"]["j_orig"][k]
        jz = data["rl"]["j_z"][k]
        for i in range(6):
            p_end = jo[i] + axis_len * jz[i]
            z_axis_lines[i].set_data_3d([jo[i, 0], p_end[0]], [jo[i, 1], p_end[1]], [jo[i, 2], p_end[2]])

        txt_j12.set_position_3d(jo[0] + np.array([0.025, -0.02, 0.02]))
        txt_j3.set_position_3d(jo[2] + np.array([0.02, 0.0, 0.02]))
        txt_j45.set_position_3d(jo[3] + np.array([0.02, 0.0, 0.02]))
        txt_j6.set_position_3d(jo[5] + np.array([0.02, 0.0, 0.015]))

        t_cur = t_vec[k]
        for c in state["cursors"]:
            c.set_xdata([t_cur, t_cur])

        c_rl = data["rl"]["clearance_mm"][k]
        ax3d.set_title(
            f"Lite 6 (seed={state['seed']}) | t = {t_cur:.2f} s | Folga RL = {c_rl:.1f} mm",
            fontsize=11,
        )

    def load_seed(seed: int):
        state["seed"] = seed
        state["frame"] = 0
        state["data"] = {m: rollout(env, model, m, seed) for m in modes}
        d = state["data"]

        if state["sphere"] is not None:
            state["sphere"].remove()
        state["sphere"] = draw_sphere(ax3d, d["rl"]["obs_center"], d["rl"]["obs_radius"])

        line = np.vstack([d["rl"]["x_start"], d["rl"]["x_end"]])
        task_line.set_data_3d(line[:, 0], line[:, 1], line[:, 2])

        all_pts = np.vstack([d[m]["r_pts"].reshape(-1, 3) for m in modes] + [line, d["rl"]["obs_center"]])
        mid = 0.5 * (all_pts.max(axis=0) + all_pts.min(axis=0))
        half = 0.55 * (all_pts.max(axis=0) - all_pts.min(axis=0)).max()
        ax3d.set_xlim(mid[0] - half, mid[0] + half)
        ax3d.set_ylim(mid[1] - half, mid[1] + half)
        ax3d.set_zlim(max(0.0, mid[2] - half), mid[2] + half)
        ax3d.set_box_aspect([1, 1, 1])

        ax_clear.clear()
        ax_err.clear()
        ax_q.clear()

        for m in modes:
            ax_clear.plot(t_vec, d[m]["clearance_mm"], color=colors[m], lw=1.6, label=labels[m])
            ax_err.plot(t_vec, d[m]["task_err_mm"], color=colors[m], lw=1.6, label=labels[m])

        ax_clear.axhline(0.0, color="k", ls="--", lw=1)
        ax_clear.set_ylabel("Folga [mm]")
        ax_clear.set_title("Distância livre à área vital (< 0 = colisão)")
        ax_clear.grid(True)
        ax_clear.legend(fontsize=7, loc="best")

        ax_err.set_ylabel("Erro [mm]")
        ax_err.set_title("Erro de seguimento da ponta (tarefa primária)")
        ax_err.grid(True)

        q_deg = np.rad2deg(d["rl"]["qs"])
        for i in range(6):
            ax_q.plot(t_vec, q_deg[:, i], color=JOINT_COLORS[i], lw=1.4, label=f"q{i+1}")
        ax_q.set_ylabel("Ângulo [°]")
        ax_q.set_xlabel("Tempo [s]")
        ax_q.set_title("Evolução das 6 juntas (controlador RL)")
        ax_q.grid(True)
        ax_q.legend(fontsize=7, ncol=3, loc="best")

        state["cursors"] = [
            ax_clear.axvline(t_vec[0], color="k", lw=1.2, alpha=0.7),
            ax_err.axvline(t_vec[0], color="k", lw=1.2, alpha=0.7),
            ax_q.axvline(t_vec[0], color="k", lw=1.2, alpha=0.7),
        ]

        update_frame(0)
        fig.canvas.draw_idle()

    # Botões e slider de controlo
    ax_btn_play = fig.add_axes([0.05, 0.03, 0.11, 0.05])
    ax_btn_seed = fig.add_axes([0.17, 0.03, 0.15, 0.05])
    ax_slider = fig.add_axes([0.36, 0.04, 0.59, 0.03])

    btn_play = Button(ax_btn_play, "Pausa")
    btn_seed = Button(ax_btn_seed, "Próx. colisão")
    slider_t = Slider(ax_slider, "Passo", 0, env.max_steps - 1, valinit=0, valstep=1)

    def on_play(_event):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pausa" if state["playing"] else "Play")

    def on_next_seed(_event):
        next_s = find_interesting_seed(env, model, state["seed"] + 1)
        state["updating"] = True
        slider_t.set_val(0)
        state["updating"] = False
        load_seed(next_s)

    def on_slider(val):
        if state["updating"]:
            return
        state["frame"] = int(val)
        update_frame(state["frame"])
        fig.canvas.draw_idle()

    btn_play.on_clicked(on_play)
    btn_seed.on_clicked(on_next_seed)
    slider_t.on_changed(on_slider)

    timer = fig.canvas.new_timer(interval=30)

    def on_timer():
        if not state["playing"]:
            return
        state["frame"] = (state["frame"] + 1) % env.max_steps
        state["updating"] = True
        slider_t.set_val(state["frame"])
        state["updating"] = False
        update_frame(state["frame"])
        fig.canvas.draw_idle()

    timer.add_callback(on_timer)
    fig.canvas.mpl_connect("close_event", lambda _evt: timer.stop())

    load_seed(state["seed"])
    timer.start()
    plt.show()


if __name__ == "__main__":
    main()