from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from lite6_nullspace_env import Lite6NullSpaceEnv

if __name__ == "__main__":
    # 16 ambientes, cada um no seu processo: experiência mais variada e treino mais rápido
    vec_env = make_vec_env(Lite6NullSpaceEnv, n_envs=16, seed=0, vec_env_cls=SubprocVecEnv)
    # Normaliza só a recompensa (as entradas já são escaladas em build_obs)
    vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True, gamma=0.99)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=512,
        gamma=0.99,
        policy_kwargs=dict(log_std_init=-1.0),  # menos acaso no início
        seed=0,  # torna o treino reprodutível
        verbose=1,
    )

    model.learn(total_timesteps=1_000_000)
    model.save("ppo_lite6_nullspace")
    print("Treino concluído e modelo guardado!")