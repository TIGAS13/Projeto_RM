"""Só lê informação do robô. Não liga motores, não limpa erros e não move nada."""
from xarm.wrapper import XArmAPI

ROBOT_IP = "192.168.1.181"


def show(name, read):
    try:
        print(f"{name}: {read()}")
    except Exception as error:
        print(f"{name}: não disponível ({error})")


arm = XArmAPI(ROBOT_IP)
try:
    show("Erro e aviso", lambda: arm.get_err_warn_code(show=True))
    show("Estado", arm.get_state)
    show("Modo", lambda: arm.mode)
    show("Ângulos [°]", lambda: arm.get_servo_angle(is_radian=False))
    show("Posição [mm, °]", lambda: arm.get_position(is_radian=False))
    show("Ferramenta: desvio [mm, °]", lambda: arm.tcp_offset)
    show("Ferramenta: peso [kg] e centro [mm]", lambda: arm.tcp_load)
    show("Autocolisão (ligada, modelo da ferramenta, medidas)", lambda: arm.self_collision_params)
    show("Sensibilidade a choques", lambda: arm.collision_sensitivity)
    show("Limites de segurança (modo reduzido e zona)", lambda: arm.get_reduced_states(is_radian=False))
finally:
    arm.disconnect()
