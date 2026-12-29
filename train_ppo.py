from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from lite6_nullspace_env import Lite6NullSpaceEnv

if __name__ == "__main__":
    # 4 ambientes em paralelo aceleram o treino no CPU
    vec_env = make_vec_env(Lite6NullSpaceEnv, n_envs=4)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        gamma=0.99,
        verbose=1,
    )

    model.learn(total_timesteps=300_000)
    model.save("ppo_lite6_nullspace")
    print("Treino concluído e modelo guardado!")