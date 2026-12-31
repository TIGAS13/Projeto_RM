import math
import os
import sys
import numpy as np
import numpy.core.numeric  # noqa: F401
import numpy.core.multiarray  # noqa: F401

# Ponte de compatibilidade: permite carregar no Docker (NumPy 1.x) modelos gravados no Windows (NumPy 2.x)
for _mod_name, _mod in list(sys.modules.items()):
    if _mod_name == "numpy.core" or _mod_name.startswith("numpy.core."):
        sys.modules[_mod_name.replace("numpy.core", "numpy._core", 1)] = _mod

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Point, Pose
from sensor_msgs.msg import JointState
from visualization_msgs.msg import (
    InteractiveMarker,
    InteractiveMarkerControl,
    Marker,
    MarkerArray,
)
from interactive_markers.interactive_marker_server import InteractiveMarkerServer

from lite6_kinematics import (
    Q_MIN,
    Q_MAX,
    SEGMENT_NAMES,
    arm_segments,
    closest_arm_info,
    closest_point_on_segment_with_t,
    forward_kinematics_chain,
    end_effector_pos,
    position_jacobian,
    segment_point_jacobian,
    damped_pinv_and_nullspace,
    limit_nullspace_velocity,
    min_arm_obstacle_clearance,
    build_obs,
)
from safety_filter import breathing_obstacle, clearance_gradient, safety_filter

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
Q_BASE = np.array([0.0, 0.35, 1.15, 0.0, 0.80, 0.0], dtype=np.float64)


def classical_nullspace_grad(
    q: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
    v_max: float = 1.2,
    d_infl: float = 0.14,
    k_gain: float = 20.0,
    eps: float = 1e-4,
) -> np.ndarray:
    d0 = min_arm_obstacle_clearance(q, obs_center, obs_radius)
    if d0 >= d_infl:
        return np.clip(-0.6 * (q - Q_BASE), -0.4, 0.4)
    grad = np.zeros(6, dtype=np.float64)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        grad[i] = (min_arm_obstacle_clearance(q + dq, obs_center, obs_radius) - d0) / eps
    return np.clip(k_gain * ((d_infl - d0) / d_infl) * grad, -v_max, v_max)


def whole_body_avoidance(
    q: np.ndarray,
    x_des: np.ndarray,
    xd_vel: np.ndarray,
    obs_center: np.ndarray,
    obs_radius: float,
    dt: float,
    d_infl: float = 0.09,
    k_rep: float = 0.32,
    k_tang: float = 0.10,
) -> np.ndarray:
    """
    Modo 'desvio_corpo': evasão de corpo inteiro nos 4 elos móveis do Lite 6.
    Aplica repulsão com Jacobiano no ponto de contacto de CADA elo (Braço,
    Cotovelo-L, Antebraço e Punho) e cede prioridade da linha quando qualquer
    parte do corpo fica perto do obstáculo.
    """
    x_cur = end_effector_pos(q)
    J_ee = position_jacobian(q)
    J_pinv, N = damped_pinv_and_nullspace(J_ee)

    # Atração suave à linha reta
    err = x_des - x_cur
    v_att = 6.0 * err
    norm_att = float(np.linalg.norm(v_att))
    if norm_att > 0.12:
        v_att = v_att * (0.12 / norm_att)
    dq_task = J_pinv @ (xd_vel + v_att)

    # Repulsão distribuída por todos os 4 elos móveis
    dq_rep = np.zeros(6, dtype=np.float64)
    c_min = float("inf")
    segs = arm_segments(q)

    for seg_idx, (a, b) in enumerate(segs):
        p_s, t_s = closest_point_on_segment_with_t(a, b, obs_center)
        r_vec = p_s - obs_center
        dist = float(np.linalg.norm(r_vec))
        c_s = dist - obs_radius
        c_min = min(c_min, c_s)

        if c_s >= d_infl or dist < 1e-6:
            continue

        n_s = r_vec / dist
        # Direção tangencial preferencial para cima (+Z) para contornar sem encravar
        up = np.array([0.0, 0.0, 1.0])
        t_dir = up - np.dot(up, n_s) * n_s
        if np.linalg.norm(t_dir) < 1e-3:
            alt = np.array([1.0, 0.0, 0.0])
            t_dir = alt - np.dot(alt, n_s) * n_s
        t_dir = t_dir / np.linalg.norm(t_dir)

        closeness = (d_infl - max(c_s, -0.02)) / d_infl
        strength = closeness ** 2
        if c_s < 0.015:
            strength += 1.5 * ((0.015 - c_s) / 0.015)

        v_rep = k_rep * strength * n_s + k_tang * (closeness ** 2) * t_dir
        J_s = segment_point_jacobian(q, seg_idx, t_s)
        # Damping robusto para evitar picos quando o ponto está perto do ombro
        J_s_pinv = J_s.T @ np.linalg.solve(J_s @ J_s.T + (0.06 ** 2) * np.eye(3), np.eye(3))
        dq_rep += J_s_pinv @ v_rep

    # Se algum elo estiver próximo do obstáculo, impede a tarefa de empurrar contra ele
    if c_min < d_infl:
        _, grad_min = clearance_gradient(q, obs_center, obs_radius)
        g_norm2 = float(np.dot(grad_min, grad_min))
        if g_norm2 > 1e-8 and float(np.dot(grad_min, dq_task)) < 0.0:
            dq_task = dq_task - (float(np.dot(grad_min, dq_task)) / g_norm2) * grad_min

    # Peso da tarefa cai suavemente para 0 se qualquer elo estiver a < 1.5 cm
    w_task = float(np.clip((c_min - 0.015) / 0.06, 0.0, 1.0))

    # Postura confortável suave no espaço nulo quando o braço está livre
    dq_posture = np.clip(-0.5 * (q - Q_BASE), -0.3, 0.3)
    dq_null = limit_nullspace_velocity(q, w_task * dq_task + dq_rep, N @ dq_posture, dt)
    dq = w_task * dq_task + dq_rep + dq_null

    # Proteção suave contra limites articulares
    margin = np.deg2rad(6.0)
    for i in range(6):
        if q[i] > Q_MAX[i] - margin and dq[i] > 0.0:
            dq[i] *= max((Q_MAX[i] - q[i]) / margin, 0.0)
        elif q[i] < Q_MIN[i] + margin and dq[i] < 0.0:
            dq[i] *= max((q[i] - Q_MIN[i]) / margin, 0.0)
    return dq


class Lite6SimNode(Node):
    def __init__(self):
        super().__init__("lite6_avoidance_sim")

        # Modos: "rl" (PPO espaço nulo) | "gradiente" (clássico espaço nulo)
        #        "sem_null" (sem desvio) | "desvio_corpo" (corpo inteiro foge da bola)
        self.declare_parameter("mode", "rl")
        self.declare_parameter("breathing", False)
        self.declare_parameter("use_safety_filter", True)
        self.declare_parameter("model_path", "ppo_lite6_nullspace")
        self.declare_parameter("obs_radius", 0.035)   # Raio físico do objeto [m]
        self.declare_parameter("arm_margin", 0.045)   # Raio real da carcaça do Lite 6 [m]

        self.mode = self.get_parameter("mode").value
        self.breathing = bool(self.get_parameter("breathing").value)
        self.use_safety_filter = bool(self.get_parameter("use_safety_filter").value)
        self.obs_radius = float(self.get_parameter("obs_radius").value)
        self.arm_margin = float(self.get_parameter("arm_margin").value)

        self.model = None
        try:
            from stable_baselines3 import PPO

            raw_path = self.get_parameter("model_path").value
            if not os.path.isabs(raw_path):
                raw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), raw_path)

            custom_objects = {
                "learning_rate": 3e-4,
                "lr_schedule": lambda _: 3e-4,
                "clip_range": lambda _: 0.2,
            }
            self.model = PPO.load(raw_path, custom_objects=custom_objects)
            self.get_logger().info(f"Modelo PPO carregado com sucesso: {raw_path}")
        except Exception as exc:
            self.get_logger().warn(f"PPO indisponível ({exc}). A usar 'gradiente'.")
            if self.mode == "rl":
                self.mode = "gradiente"

        self.dt = 0.02  # 50 Hz
        self.q = Q_BASE.copy()
        pts0 = forward_kinematics_chain(self.q)
        self.x_a = pts0[-1].copy()
        self.x_b = self.x_a + np.array([0.0, 0.20, 0.0])  # 20 cm ao longo de +Y
        self.seg_time = 5.0
        self.progress = 0.0
        self.direction = 1.0
        self.t = 0.0
        self.trail: list[np.ndarray] = []

        # Posição inicial perto do percurso do antebraço/cotovelo
        self.obs_base = np.array([0.23, 0.14, 0.34], dtype=np.float64)
        self.declare_parameter("obs_x", float(self.obs_base[0]))
        self.declare_parameter("obs_y", float(self.obs_base[1]))
        self.declare_parameter("obs_z", float(self.obs_base[2]))

        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/lite6_viz", 10)
        self._setup_interactive_marker()

        self.add_on_set_parameters_callback(self._on_params)
        self.timer = self.create_timer(self.dt, self._step)
        self.get_logger().info(
            f"Simulador pronto | mode={self.mode} | r_eff={self.obs_radius + self.arm_margin:.3f} m"
        )

    def _move_obstacle(self, pos: np.ndarray):
        self.obs_base = pos.copy()
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, self.obs_base)
        pose.orientation.w = 1.0
        self.im_server.setPose("vital_area", pose)
        self.im_server.applyChanges()

    def _on_params(self, params):
        valid_modes = ("rl", "gradiente", "sem_null", "desvio_corpo")
        for p in params:
            if p.name == "mode":
                if p.value not in valid_modes:
                    return SetParametersResult(successful=False, reason=f"Usa um de: {valid_modes}")
                if p.value == "rl" and self.model is None:
                    return SetParametersResult(successful=False, reason="Modelo PPO não carregado.")
                self.mode = p.value
                self.trail.clear()
                self.get_logger().info(f"Modo alterado para: {self.mode}")
            elif p.name == "breathing":
                self.breathing = bool(p.value)
            elif p.name == "use_safety_filter":
                self.use_safety_filter = bool(p.value)
            elif p.name == "obs_radius":
                self.obs_radius = float(p.value)
            elif p.name == "arm_margin":
                self.arm_margin = float(p.value)
            elif p.name in ("obs_x", "obs_y", "obs_z"):
                idx = {"obs_x": 0, "obs_y": 1, "obs_z": 2}[p.name]
                pos = self.obs_base.copy()
                pos[idx] = float(p.value)
                self._move_obstacle(pos)
        return SetParametersResult(successful=True)

    def _setup_interactive_marker(self):
        self.im_server = InteractiveMarkerServer(self, "obstacle_control")
        im = InteractiveMarker()
        im.header.frame_id = "link_base"
        im.name = "vital_area"
        im.description = "Area Vital (arrasta X/Y/Z)"
        im.scale = 0.16
        im.pose.position.x, im.pose.position.y, im.pose.position.z = map(float, self.obs_base)
        im.pose.orientation.w = 1.0

        s = math.sqrt(0.5)
        for name, (qw, qx, qy, qz) in (
            ("move_x", (1.0, 0.0, 0.0, 0.0)),
            ("move_y", (s, 0.0, 0.0, s)),
            ("move_z", (s, 0.0, -s, 0.0)),
        ):
            ctrl = InteractiveMarkerControl()
            ctrl.name = name
            ctrl.orientation.w, ctrl.orientation.x = qw, qx
            ctrl.orientation.y, ctrl.orientation.z = qy, qz
            ctrl.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
            im.controls.append(ctrl)

        self.im_server.insert(im, feedback_callback=self._on_marker_drag)
        self.im_server.applyChanges()

    def _on_marker_drag(self, feedback):
        pos = feedback.pose.position
        self.obs_base = np.array([pos.x, pos.y, pos.z], dtype=np.float64)

    def _step(self):
        self.t += self.dt
        r_eff = self.obs_radius + self.arm_margin

        if self.breathing:
            obs_pos, obs_vel = breathing_obstacle(self.obs_base, self.t, amplitude=0.015, freq=0.25)
        else:
            obs_pos, obs_vel = self.obs_base.copy(), np.zeros(3)

        s = self.progress / self.seg_time
        x_des = self.x_a + s * (self.x_b - self.x_a)
        xd_vel = self.direction * (self.x_b - self.x_a) / self.seg_time

        beta = 1.0
        if self.mode == "desvio_corpo":
            dq = whole_body_avoidance(self.q, x_des, xd_vel, obs_pos, r_eff, self.dt)
        else:
            x_cur = end_effector_pos(self.q)
            J = position_jacobian(self.q)
            J_pinv, N = damped_pinv_and_nullspace(J)
            dq_move = J_pinv @ xd_vel
            dq_hold = J_pinv @ (12.0 * (x_des - x_cur))

            if self.mode == "sem_null":
                dq_null = np.zeros(6)
            else:
                if self.mode == "rl" and self.model is not None:
                    obs = build_obs(self.q, xd_vel, obs_pos, r_eff)
                    action, _ = self.model.predict(obs, deterministic=True)
                    dq_raw = np.clip(action, -1.0, 1.0) * 1.2
                else:
                    dq_raw = classical_nullspace_grad(self.q, obs_pos, r_eff)

                if self.use_safety_filter:
                    dq_null, beta = safety_filter(
                        self.q, dq_move, dq_hold, N @ dq_raw, N, obs_pos, obs_vel, r_eff, self.dt
                    )
                else:
                    dq_null = limit_nullspace_velocity(self.q, dq_move + dq_hold, N @ dq_raw, self.dt)

            dq = beta * dq_move + dq_hold + dq_null

        peak = float(np.max(np.abs(dq)))
        if peak > 1.2:
            dq = dq * (1.2 / peak)
        self.q = np.clip(self.q + dq * self.dt, Q_MIN + 0.02, Q_MAX - 0.02)

        self.progress += self.direction * beta * self.dt
        if self.progress >= self.seg_time:
            self.progress, self.direction = self.seg_time, -1.0
        elif self.progress <= 0.0:
            self.progress, self.direction = 0.0, 1.0

        x_now = end_effector_pos(self.q)
        self.trail.append(x_now)
        if len(self.trail) > 350:
            self.trail.pop(0)

        self._publish_joint_states()
        self._publish_markers(obs_pos, x_des, x_now, r_eff, beta)

    def _publish_joint_states(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = self.q.tolist()
        self.pub_js.publish(msg)

    def _publish_markers(self, obs_pos, x_des, x_now, r_eff, beta):
        stamp = self.get_clock().now().to_msg()
        seg_idx, _, p_arm, dist = closest_arm_info(self.q, obs_pos)
        clear_mm = (dist - r_eff) * 1000.0
        err_mm = float(np.linalg.norm(x_des - x_now) * 1000.0)

        arr = MarkerArray()

        # 0: Esfera física do obstáculo (cor = folga real da carcaça)
        m_obs = Marker()
        m_obs.header.frame_id, m_obs.header.stamp = "link_base", stamp
        m_obs.ns, m_obs.id, m_obs.type, m_obs.action = "scene", 0, Marker.SPHERE, Marker.ADD
        m_obs.pose.position.x, m_obs.pose.position.y, m_obs.pose.position.z = map(float, obs_pos)
        m_obs.scale.x = m_obs.scale.y = m_obs.scale.z = 2.0 * self.obs_radius
        if clear_mm < 0.0:
            m_obs.color.r, m_obs.color.g, m_obs.color.b, m_obs.color.a = 1.0, 0.1, 0.1, 0.92
        elif clear_mm < 25.0:
            m_obs.color.r, m_obs.color.g, m_obs.color.b, m_obs.color.a = 1.0, 0.6, 0.0, 0.88
        else:
            m_obs.color.r, m_obs.color.g, m_obs.color.b, m_obs.color.a = 0.2, 0.85, 0.3, 0.88
        arr.markers.append(m_obs)

        # 1: Margem efetiva (obstáculo + meia espessura da carcaça do Lite 6)
        m_shell = Marker()
        m_shell.header.frame_id, m_shell.header.stamp = "link_base", stamp
        m_shell.ns, m_shell.id, m_shell.type, m_shell.action = "scene", 1, Marker.SPHERE, Marker.ADD
        m_shell.pose.position = m_obs.pose.position
        m_shell.scale.x = m_shell.scale.y = m_shell.scale.z = 2.0 * r_eff
        m_shell.color.r, m_shell.color.g, m_shell.color.b, m_shell.color.a = 1.0, 0.2, 0.2, 0.18
        arr.markers.append(m_shell)

        # 2: Linha reta de referência (tarefa médica)
        m_line = Marker()
        m_line.header.frame_id, m_line.header.stamp = "link_base", stamp
        m_line.ns, m_line.id, m_line.type, m_line.action = "scene", 2, Marker.LINE_STRIP, Marker.ADD
        m_line.scale.x = 0.004
        m_line.color.r, m_line.color.g, m_line.color.b, m_line.color.a = 0.0, 0.85, 1.0, 0.9
        m_line.points = [
            Point(x=float(self.x_a[0]), y=float(self.x_a[1]), z=float(self.x_a[2])),
            Point(x=float(self.x_b[0]), y=float(self.x_b[1]), z=float(self.x_b[2])),
        ]
        arr.markers.append(m_line)

        # 3: Rasto real da ponta
        m_trail = Marker()
        m_trail.header.frame_id, m_trail.header.stamp = "link_base", stamp
        m_trail.ns, m_trail.id, m_trail.type, m_trail.action = "scene", 3, Marker.LINE_STRIP, Marker.ADD
        m_trail.scale.x = 0.005
        m_trail.color.r, m_trail.color.g, m_trail.color.b, m_trail.color.a = 1.0, 0.9, 0.1, 0.95
        m_trail.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in self.trail]
        arr.markers.append(m_trail)

        # 4: Segmento entre o ponto mais próximo do corpo (com canto em L) e o obstáculo
        m_dist = Marker()
        m_dist.header.frame_id, m_dist.header.stamp = "link_base", stamp
        m_dist.ns, m_dist.id, m_dist.type, m_dist.action = "scene", 4, Marker.LINE_STRIP, Marker.ADD
        m_dist.scale.x = 0.005
        m_dist.color.r, m_dist.color.g, m_dist.color.b, m_dist.color.a = 1.0, 0.0, 1.0, 0.95
        m_dist.points = [
            Point(x=float(p_arm[0]), y=float(p_arm[1]), z=float(p_arm[2])),
            Point(x=float(obs_pos[0]), y=float(obs_pos[1]), z=float(obs_pos[2])),
        ]
        arr.markers.append(m_dist)

        # 5: Texto 3D com estado e elo crítico
        m_txt = Marker()
        m_txt.header.frame_id, m_txt.header.stamp = "link_base", stamp
        m_txt.ns, m_txt.id, m_txt.type, m_txt.action = "scene", 5, Marker.TEXT_VIEW_FACING, Marker.ADD
        m_txt.pose.position.x = float(obs_pos[0])
        m_txt.pose.position.y = float(obs_pos[1])
        m_txt.pose.position.z = float(obs_pos[2] + r_eff + 0.06)
        m_txt.scale.z = 0.025
        m_txt.color.r = m_txt.color.g = m_txt.color.b = m_txt.color.a = 1.0
        m_txt.text = (
            f"Modo: {self.mode} | Elo: {SEGMENT_NAMES[seg_idx]}\n"
            f"Folga: {clear_mm:.1f} mm | Erro ponta: {err_mm:.1f} mm | Vel: {beta*100:.0f}%"
        )
        arr.markers.append(m_txt)

        self.pub_markers.publish(arr)


def main():
    rclpy.init()
    node = Lite6SimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()