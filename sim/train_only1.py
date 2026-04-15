from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback
from env import RobotWalkEnv
import os

CHECKPOINT_DIR = "models/checkpoints"
FINAL_MODEL = "models/robot_walk_ppo"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

env = RobotWalkEnv()

# Save every 50k steps
checkpoint_callback = CheckpointCallback(
    save_freq=50_000,
    save_path=CHECKPOINT_DIR,
    name_prefix="robot_walk"
)

# Resume from latest checkpoint if it exists, otherwise start fresh
checkpoints = sorted([f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".zip")])
if checkpoints:
    latest = os.path.join(CHECKPOINT_DIR, checkpoints[-1])
    print(f"Resuming from {latest}")
    model = PPO.load(latest, env=env)
else:
    print("Starting fresh training")
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4)

model.learn(total_timesteps=1_000_000, callback=checkpoint_callback, reset_num_timesteps=False)
model.save(FINAL_MODEL)
print("Training complete!")
