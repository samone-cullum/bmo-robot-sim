from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from env import RobotWalkEnv
import os

def make_env():
    def _init():
        return RobotWalkEnv()
    return _init

if __name__ == "__main__":
    CHECKPOINT_DIR = "models/checkpoints"
    FINAL_MODEL = "models/robot_walk_ppo"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    num_envs = 6

    try:
        env = SubprocVecEnv([make_env() for _ in range(num_envs)])
        print("Using SubprocVecEnv")
    except Exception as e:
        print(f"SubprocVecEnv failed ({e}), falling back to DummyVecEnv")
        env = DummyVecEnv([make_env() for _ in range(num_envs)])

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="robot_walk"
    )

    checkpoints = sorted(
        [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".zip")],
        key=lambda x: int(x.split("_")[-2])
    )
    if checkpoints:
        latest = os.path.join(CHECKPOINT_DIR, checkpoints[-1])
        print(f"Resuming from {latest}")
        model = PPO.load(latest, env=env, verbose=1,
                         custom_objects={
                             "learning_rate": 1e-4,  # lower from 3e-4
                             "clip_range": 0.1,  # lower from 0.2
                             "n_steps": 4096,  # more steps before update
                         })
    else:
        print("Starting fresh training")
        model = PPO("MlpPolicy", env, verbose=1,
        learning_rate=1e-4,
        clip_range=0.1,
        n_steps=4096,
        ent_coef=0.05,
        gamma=0.99,
        batch_size=128,
    )

    model.learn(total_timesteps=5_000_000, callback=checkpoint_callback, reset_num_timesteps=False)
    model.save(FINAL_MODEL)
    print("Training complete!")

#env = RobotWalkEnv()

#model = PPO("MlpPolicy", env, verbose=1,
            #learning_rate=1e-4,
            #clip_range=0.1,
            #n_steps=4096,
            #ent_coef=0.05,
            #gamma=0.99,
            #batch_size=128,
            #)
#model.learn(total_timesteps=1_000_000)
#model.save("robot_walk_ppo")