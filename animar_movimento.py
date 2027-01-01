"""Nó ROS 2: mostra no RViz o Lite 6, o órgão a respirar e a linha da ponta. Não se liga ao robô."""
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from lite6_kinematics import end_effector_pos, min_arm_obstacle_clearance, rotation_angle, tool_rotation

FRAME = "link_base"
RATE = 30.0         # imagens por segundo
PAUSE = 2.0         # pausa entre movimentos [s]
TITLES = {"sem_desvio": "SEM-DESVIO", "com_desvio": "COM-DESVIO"}

GREEN = ColorRGBA(r=0.1, g=0.7, b=0.3, a=0.8)
RED = ColorRGBA(r=0.9, g=0.1, b=0.1, a=0.9)
BLUE = ColorRGBA(r=0.1, g=0.4, b=0.9, a=1.0)
GRAY = ColorRGBA(r=0.3, g=0.3, b=0.3, a=1.0)


class MovementPlayer(Node):
    def __init__(self):
        super().__init__("animar_movimento")
        self.speed = self.declare_parameter("velocidade", 1.0).value
        path = Path(__file__).parent / "movimentos.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.organ = data["orgao"]
        self.center = np.array(self.organ["centro_m"])

        self.movements = []
        for name, title in TITLES.items():
            points = np.deg2rad(data[name]["angulos_graus"])
            speeds = np.deg2rad(data[name]["velocidades_graus_s"])
            # Tempo de cada troço = ângulo da junta que mais roda / velocidade
            seconds = np.abs(np.diff(points, axis=0)).max(axis=1) / speeds
            times = np.concatenate([[0.0], np.cumsum(seconds)])
            self.movements.append((title, points, times))

        self.index = 0
        self.trail = []
        self.min_clearance = np.inf
        self.t0 = time.monotonic()
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "marcadores", 10)
        self.create_timer(1.0 / RATE, self.update)

    def update(self):
        title, points, times = self.movements[self.index]
        t = (time.monotonic() - self.t0) * self.speed
        if t > times[-1] + PAUSE:
            self.index = (self.index + 1) % len(self.movements)
            self.t0 = time.monotonic()
            self.trail = []
            self.min_clearance = np.inf
            return

        # Ângulos neste instante, interpolados entre os pontos
        t_move = min(t, times[-1])
        q = np.array([np.interp(t_move, times, points[:, i]) for i in range(6)])

        phase = 2.0 * np.pi * self.organ["frequencia_hz"] * t_move
        center = self.center + np.array([0.0, 0.0, self.organ["amplitude_m"] * np.sin(phase)])
        clearance = min_arm_obstacle_clearance(q, center, self.organ["raio_m"]) * 1000.0
        self.min_clearance = min(self.min_clearance, clearance)
        self.trail.append(Point(**dict(zip("xyz", end_effector_pos(q).tolist()))))

        self.publish_joints(q)
        self.publish_markers(title, center, clearance, rotation_angle(q, tool_rotation(points[0])))

    def publish_joints(self, q):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [f"joint{i}" for i in range(1, 7)]
        msg.position = q.tolist()
        self.joint_pub.publish(msg)

    def marker(self, marker_id, kind, position, size, color):
        m = Marker()
        m.header.frame_id = FRAME
        m.id, m.type = marker_id, kind
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in position)
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
        m.color = color
        return m

    def publish_markers(self, title, center, clearance, rotation):
        diameter = 2.0 * self.organ["raio_m"]
        organ = self.marker(0, Marker.SPHERE, center, [diameter] * 3, RED if clearance < 0.0 else GREEN)
        trail = self.marker(1, Marker.LINE_STRIP, [0, 0, 0], [0.004, 0, 0], BLUE)
        trail.points = self.trail
        text = self.marker(2, Marker.TEXT_VIEW_FACING, [0.0, 0.0, 0.66], [0, 0, 0.045], GRAY)
        # Sem espaços nem acentos: o RViz pode desenhá-los mal
        text.text = f"{title}\nfolga={clearance:.0f}mm\nmenor={self.min_clearance:.0f}mm\npinca={rotation:.0f}graus"
        self.marker_pub.publish(MarkerArray(markers=[organ, trail, text]))


def main():
    rclpy.init()
    node = MovementPlayer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
