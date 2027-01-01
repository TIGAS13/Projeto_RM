import csv
import json
import time

from xarm.wrapper import XArmAPI

# ================= CONFIGURAÇÃO =================
ROBOT_IP = "192.168.1.176"   # O que o Studio mostra. É o mesmo para simulação e robô real
SIMULATION = False            # True = só o robô virtual se mexe | False = MOVE O ROBÔ REAL
MOVEMENT = "com_desvio"      # "sem_desvio" | "com_desvio"
TOOL = "gripper"             # O que está MONTADO e escolhido no Studio: "gripper" | "ventosa" | "nada"
SPEED_FACTOR = 1.0           # 1.0 = velocidade planeada (36 s; juntas no máximo a 10 °/s)
MIN_SPEED = 1.0              # [°/s] mínimo indicado no manual da UFACTORY
ACCELERATION = 60.0          # [°/s²]
# ================================================

# Número com que o robô identifica cada ferramenta (há um para o xArm e outro para o Lite 6)
TOOL_MODELS = {"nada": (0,), "gripper": (1, 7), "ventosa": (2, 8)}


def report(arm):
    return (
        f"erro={arm.error_code}, aviso={arm.warn_code}, estado={arm.state}, modo={arm.mode}, "
        f"simulação={arm.is_simulation_robot}, ângulos={read_angles(arm)}"
    )


def read_angles(arm):
    _, angles = arm.get_servo_angle(is_radian=False, is_real=not SIMULATION)
    return [round(a, 1) for a in angles[:6]]


def check(arm, code, action):
    if code != 0 or arm.has_error:
        raise RuntimeError(f"Parou em '{action}': código={code}, {report(arm)}")


def wait_until(arm, condition, seconds, action):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise RuntimeError(f"Sem resposta em '{action}': {report(arm)}")
        time.sleep(0.1)


def prepare(arm):
    """Liga os motores (só funciona fora da simulação), escolhe simulação ou real e o modo de posição."""
    check(arm, 0, "ligação: há um erro por resolver no Studio")
    arm.set_state(4)
    arm.set_simulation_robot(False)
    wait_until(arm, lambda: not arm.is_simulation_robot, 3, "sair da simulação")
    arm.motion_enable(enable=True)
    check(arm, arm.set_simulation_robot(SIMULATION), "escolher simulação ou real")
    wait_until(arm, lambda: arm.is_simulation_robot == SIMULATION, 3, "escolher simulação ou real")
    check(arm, arm.set_mode(0), "modo de posição")
    check(arm, arm.set_state(0), "ficar pronto")
    wait_until(arm, lambda: arm.get_state()[1] in (1, 2) and arm.mode == 0, 3, "ficar pronto")


def check_start(arm, start):
    """No robô real, só arranca da posição zero ou do início do movimento."""
    current = read_angles(arm)
    print("Ângulos atuais [°]:", current)
    near_start = max(abs(c - s) for c, s in zip(current, start)) < 15.0
    near_zero = max(abs(c) for c in current) < 5.0
    if not (near_start or near_zero):
        raise RuntimeError(f"Leva o robô no Studio, devagar, até estes ângulos: {[round(a) for a in start]}")


def send_point(arm, movement, k):
    """Envia o ponto k. radius=0: passa sem parar; None: trava (usado onde a ponta volta para trás)."""
    speed = max(movement["velocidades_graus_s"][k - 1] * SPEED_FACTOR, MIN_SPEED)
    stop_here = k in movement["inversoes"]
    return arm.set_servo_angle(
        angle=movement["angulos_graus"][k], speed=speed, mvacc=ACCELERATION,
        is_radian=False, radius=None if stop_here else 0, wait=False,
    )


def problem(message):
    """Um problema de configuração impede o robô real, mas na simulação só avisa."""
    if SIMULATION:
        print("AVISO (impede o robô real):", message)
    else:
        raise RuntimeError(message)


def check_settings(arm, movement):
    """Compara o que está configurado no robô com o que está montado e com o movimento."""
    print("Ferramenta: desvio", arm.tcp_offset, "| peso", arm.tcp_load)
    configured = int(arm.self_collision_params[1])
    if configured not in TOOL_MODELS[TOOL]:
        problem(
            f"No Studio está outra ferramenta (modelo {configured}), mas aqui TOOL = \"{TOOL}\". "
            "Escolhe a certa em Live Control > End Effector."
        )

    code, states = arm.get_reduced_states(is_radian=False)
    if code != 0 or len(states) < 6:
        print("AVISO: não foi possível ler os limites de segurança.")
        return
    reduced_on, zone, max_tip, max_joint, joint_ranges, zone_on = states[:6]
    print(f"Modo reduzido: {bool(reduced_on)} (ponta até {max_tip} mm/s, juntas até {max_joint} °/s)")
    if reduced_on:
        fastest = max(movement["velocidades_graus_s"]) * SPEED_FACTOR
        if max(fastest, 12.0) > max_joint:
            problem(f"O modo reduzido limita as juntas a {max_joint} °/s. Desliga-o no Studio.")
        for i in range(6):
            low, high = joint_ranges[2 * i], joint_ranges[2 * i + 1]
            values = [q[i] for q in movement["angulos_graus"]]
            if min(values) < low or max(values) > high:
                problem(f"O modo reduzido limita q{i + 1} a [{low}°, {high}°]. Desliga-o no Studio.")
    if zone_on:
        x_max, x_min, y_max, y_min, z_max, z_min = zone
        for x, y, z in movement["ponta_mm"]:
            inside = x_min < x < x_max and y_min < y < y_max and z_min < z < z_max
            if not inside:
                problem(f"A ponta da pinça sai da zona de segurança em x={x}, y={y}, z={z} mm.")
                break


def go_to_start(arm, movement):
    return arm.set_servo_angle(
        angle=movement["angulos_graus"][0], speed=12, mvacc=ACCELERATION, is_radian=False, wait=True
    )


def controller_check(arm, movement):
    """
    O controlador verifica o movimento todo SEM MEXER o robô: autocolisão (com a ferramenta
    configurada), limites das juntas e da zona, e velocidade. Não prevê cabos nem objetos.
    """
    if tuple(arm.version_number) < (1, 11, 100):
        raise RuntimeError("Firmware demasiado antigo para verificar sem mover.")
    before = read_angles(arm)
    answered = True
    try:
        for k in range(len(movement["angulos_graus"])):
            # 1 = verificar a partir de onde o robô está; 3 = a partir do ponto anterior
            arm.set_only_check_type(1 if k == 0 else 3)
            code = go_to_start(arm, movement) if k == 0 else send_point(arm, movement, k)
            if code == 3:  # sem resposta
                answered = False
                break
            if code != 0:
                raise RuntimeError(
                    f"O controlador recusa o ponto {k} (código={code}, erro={arm.only_check_result}). Nada foi movido."
                )
    finally:
        arm.set_only_check_type(0)
    if max(abs(a - b) for a, b in zip(before, read_angles(arm))) > 0.5:
        raise RuntimeError("O robô mexeu-se durante a verificação. Não continuar.")
    if answered:
        print("Verificação do controlador: movimento aceite.")
        return
    # Sem resposta não há verificação, mas confirma-se que nada ficou por executar
    check(arm, 0, "verificação sem resposta")
    if arm.get_cmdnum()[1] != 0:
        raise RuntimeError("Ficaram comandos pendentes no robô. Reinicia-o antes de continuar.")
    print("AVISO: o robô não respondeu à verificação prévia. Continua sem ela.")


def main():
    with open("movimentos.json", encoding="utf-8") as f:
        movement = json.load(f)[MOVEMENT]
    points = movement["angulos_graus"]

    try:
        arm = XArmAPI(ROBOT_IP)
    except Exception as error:
        raise SystemExit(f"Não há ligação a {ROBOT_IP} ({error}). Robô ligado? Cabo? IP certo? Testa: ping {ROBOT_IP}")
    time.sleep(0.5)
    log = []
    try:
        prepare(arm)
        print("MODO:", "SIMULAÇÃO" if SIMULATION else "ROBÔ REAL", "|", MOVEMENT)
        check_settings(arm, movement)
        if not SIMULATION:
            check_start(arm, points[0])

        if not SIMULATION:  # em simulação, o robô não responde a esta verificação
            controller_check(arm, movement)

        check(arm, go_to_start(arm, movement), "ir para o início")

        # Envia todos os pontos de uma vez; o controlador guarda-os e planeia o movimento
        for k in range(1, len(points)):
            check(arm, send_point(arm, movement, k), f"enviar ponto {k}")

        # Acompanha o movimento e regista os ângulos
        t0 = time.monotonic()
        still = 0
        while still < 5:  # parado e sem pontos por executar durante meio segundo
            check(arm, 0, "movimento")
            if arm.get_state()[1] >= 3:
                raise RuntimeError(f"O robô foi parado: {report(arm)}")
            log.append([round(time.monotonic() - t0, 2), *read_angles(arm)])
            idle = arm.get_state()[1] == 2 and arm.get_cmdnum()[1] == 0
            still = still + 1 if idle else 0
            time.sleep(0.1)

        final_error = max(abs(a - b) for a, b in zip(read_angles(arm), points[-1]))
        if final_error > 1.0:
            raise RuntimeError(f"Não chegou ao último ponto (faltam {final_error:.1f}°): {report(arm)}")
        print("Movimento concluído.")
    finally:
        with open(f"registo_{MOVEMENT}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "q1", "q2", "q3", "q4", "q5", "q6"])
            writer.writerows(log)
        arm.set_state(4)
        arm.disconnect()


if __name__ == "__main__":
    main()
