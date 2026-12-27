# Resumo do Projeto — Robótica Médica (RL no UFactory Lite 6)

## 1. Objetivo e Arquitetura
Projeto da **Secção 4 (*Research*)** de Robótica Médica (DEEC/FCTUC), ligando o controlo no espaço nulo da **Secção 3** ao manipulador real **UFactory Lite 6**, com prazo estimado de 4 a 6 semanas.

* **Abordagem escolhida:** Evitamento de áreas vitais no espaço nulo com *Reinforcement Learning* (RL) híbrido, sem necessidade de sensor de força/binário nem câmara (descartada a admitância variável anisotrópica para manter viabilidade).
* **Redundância (Cenário A):** Tarefa primária de posição 3D ($m = 3$) num robô de 6 DOF $\implies$ **3 graus de redundância**. A junta `q6` ($d_6 = 0.0615\text{ m}$ coaxial) não afeta a posição da ponta e fica totalmente no espaço nulo.
* **Lei de controlo:**
  $$\dot{q} = J^\dagger(q)\,\dot{x}_d + \underbrace{(I - J^\dagger(q)J(q))}_{N(q)}\,\pi_\theta(s)$$
  * $J^\dagger$ calculada por inversa amortecida (*Damped Least Squares*, `damping = 1e-3`) para evitar singularidades.
  * $J(q)N(q) = 0$ garante que a ação da rede neuronal $\pi_\theta(s)$ não desvia a ponta da trajetória linear.
* **Treino *Sim-to-Real*:** Treino feito integralmente em simulação cinemática (Python/NumPy) com *Domain Randomization* do obstáculo; apenas a política já treinada (`.zip`) é usada fora da simulação.
* **Deteção do obstáculo ("copo"):**
  * *Fase atual:* registo pré-operatório por contacto (tocar manualmente no copo em modo *free-drive* e ler `(x, y, z)` via API).
  * *Extensão opcional:* webcam + marcador ArUco (OpenCV) para obstáculo móvel.

---

## 2. Ambiente e Ficheiros

* **Sistema / IDE:** Windows nativo (evitar WSL2 para rede local direta) + PyCharm com ambiente virtual `(Projeto_RM)` em `C:\Users\tiago\Desktop\Universidade\MEEC\2º Ano\Robótica Médica\Projeto` (resolvido conflito inicial com o interpretador `Python 3.14 (Projeto)` e o atalho `python3` da Microsoft Store).
* **Bibliotecas principais:** `numpy-2.5.5`, `scipy-1.18.1`, `matplotlib-3.11.2`, `gymnasium-1.4.0`, `stable-baselines3-2.9.2`, `torch-2.16.0`, `tensorboard-2.22.0`, `opencv-python-5.1.0.95` e `xarm-python-sdk-1.18.16`.
* **Comunicação por Wi-Fi:** Possível via TCP/IP se o portátil e o controlador do Lite 6 estiverem na mesma LAN (router do laboratório; redes como *eduroam* costumam bloquear). Usar taxa moderada (20–30 Hz) e validar estabilidade com `ping -n 30 <IP>`.

| Ficheiro | Função principal |
| :--- | :--- |
| `lite6_kinematics.py` | Tabela MDH nominal do Lite 6, limites `Q_MIN`/`Q_MAX` (`±360°, ±150°, [-3.5°, 300°], ±360°, ±124°, ±360°`), FK, Jacobiano numérico `3×6`, DLS + $N(q)$, distância segmento-ponto (`2→3`, `3→4`, `4→6`) e folga ($d_{\min} - r_{\text{obs}}$). |
| `lite6_nullspace_env.py` | Ambiente `Gymnasium` (`dt=0.02 s`, `200 passos / 4.0 s`, `v_max=1.2 rad/s`, `safe_margin=0.06 m`, `kp_task=15.0`). Estado de 20 floats (`q`, `ee`, `xd_vel`, `elbow`, `obs_center - elbow`, `clearance`, `manip`); ação de 6 floats em `[-1, 1]`. `reset()` atualizado para aceitar `options` fixo e garantir folga inicial $\ge 4\text{ cm}$ (`obs_radius ∈ [0.04, 0.06] m`). |
| `train_ppo.py` | Treino PPO (`MlpPolicy`, `n_envs=4`, `lr=3e-4`, `n_steps=1024`, `batch_size=128`, `gamma=0.99`, `total_timesteps=300_000`) $\to$ guarda `ppo_lite6_nullspace.zip`. |
| `eval_and_plot.py` | Compara `Sem espaço nulo`, `Gradiente clássico` e `RL (PPO)` em 30 cenários aleatórios. |
| `visualize_interactive.py` | Interface 3D em Matplotlib com eixos `Z1`–`Z6` a cores, canto em L do cotovelo, botões *Pausa/Play* e *Próx. colisão*, *slider* de tempo e gráficos de folga, erro e $q_1\dots q_6$. |
| `connect_test_lite6.py` | Script proposto só de leitura para testar ligação e comparar `get_position()` do SDK vs. `end_effector_pos(q)` MDH. |
| `deploy_lite6.py` | Controlo online **no portátil** (`DRY_RUN=True` por defeito, `SPEED_SCALE=0.40`, `DT=0.04 s` / 25 Hz, `MAX_JOINT_VEL=0.50 rad/s`, `Z_MIN_TABLE=0.05 m`, registo manual do copo). |
| `export_for_studio.py` | Pré-calcula a trajetória no portátil e gera `run_studio_rl.py` (apenas `time` + `XArmAPI`, sem `numpy`/`torch`/`.zip`) para correr no simulador do **UFactory Studio**. |

---

## 3. Resultados em Simulação (30 episódios)

| Avaliação | Controlador | Colisões (%) | Folga mín. média [mm] | Erro máx. ponta [mm] |
| :--- | :--- | :---: | :---: | :---: |
| **1.ª (sem folga mín. no `reset`)** | Sem espaço nulo | 40.0 | 3.25 | 0.95 |
| **1.ª (sem folga mín. no `reset`)** | Gradiente clássico | 23.3 | 12.21 | 0.95 |
| **1.ª (sem folga mín. no `reset`)** | RL (PPO) | 20.0 | 21.27 | 0.95 |
| **2.ª (folga inicial $\ge 4\text{ cm}$ + re-treino)** | Sem espaço nulo | 10.0 | 21.96 | 0.95 |
| **2.ª (folga inicial $\ge 4\text{ cm}$ + re-treino)** | Gradiente clássico | 6.7 | 30.93 | 0.95 |
| **2.ª (folga inicial $\ge 4\text{ cm}$ + re-treino)** | RL (PPO) | **0.0** | **55.36** | 0.95 |

*(O erro máximo idêntico de `0.95 mm` nos três controladores corresponde apenas ao avanço discreto do 1.º passo antes de `kp_task` convergir para `~0.0 mm`.)*

---

## 4. Problemas Encontrados e Estado Atual

* **Visualização com "4 ou 5 juntas" / falsa colisão:** `J1/J2` e `J4/J5` partilham origens na tabela MDH (resolvido desenhando eixos `Z1`–`Z6` em `visualize_interactive.py`). Na vista inicial (`seed=1`, `t = 0.06 s`), o braço parecia atravessar a esfera apenas por perspetiva/transparência do Matplotlib, sendo a folga real `55.6 mm`.
* **`ModuleNotFoundError: No module named 'numpy'` no UFactory Studio:** ocorreu ao executar `deploy_lite6.py` dentro do controlador (`/home/uf/.UFACTORY/projects/test/lite6/python/RM/deploy_lite6.py`), que não tem bibliotecas científicas instaladas. **Solução:** correr `deploy_lite6.py` externamente no PyCharm, ou usar `export_for_studio.py` para gerar `run_studio_rl.py` em Python puro para simulação no Studio.
* **`RuntimeError: Passo 110: atingiria limite articular!` em `export_for_studio.py`:** ocorreu em $t_{\text{virt}} = 1.76\text{ s}$. Causas prováveis: `q5` perto do limite de `±124°` (observado em `visualize_interactive.py`), `OBS_RADIUS_EFF = 0.07 m` acima da gama de treino `[0.04, 0.06] m`, e falta de atenuação de limite no espaço nulo.
* **Correção pendente de teste:** nova `generate_waypoints()` em `export_for_studio.py` com margem suave de `5°` (escala apenas $\alpha \in [0, 1]$ em $N\dot{q}_0$ para preservar $JN=0$) e relatório exato da junta/ângulo caso haja violação.

---

## 5. Próximos Passos

1. Correr `python export_for_studio.py` atualizado no PyCharm e verificar `Passos limitados`, folga mínima e eventual aviso de junta.
2. Se `OBS_RADIUS_EFF = 0.07 m` continuar a saturar juntas ou degradar a folga, testar com `ARM_SAFETY_MARGIN = 0.02` ou retreinar o PPO alargando `obs_radius` até `0.08 m`, reforçando a penalização de limites articulares e incluindo em `_get_obs()` o vetor do ponto mais próximo dos elos ao obstáculo.
3. Carregar `run_studio_rl.py` no **UFactory Studio** (em modo de simulação; confirmar IP interno, tipicamente `127.0.0.1`, e compatibilidade de `set_mode(1)`/`set_servo_angle_j`) e comparar `rl`, `gradiente` e `sem_null` com o mesmo `OBS_CENTER`.
4. No laboratório: validar `ping -n 30 <IP>`, correr `connect_test_lite6.py` em 3–4 posturas para confirmar a tabela MDH vs. SDK (erro $\le 1\text{–}2\text{ mm}$), fazer o 1.º ensaio real sem o copo com `SPEED_SCALE` baixo e botão de emergência acessível, e só depois ativar o registo manual do copo e recolher métricas finais (opcionalmente adicionando um teste de stress com mínimos locais e/ou webcam + ArUco).