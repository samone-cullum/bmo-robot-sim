from stable_baselines3 import PPO
from env import RobotWalkEnv
import pybullet as p
import time

# Load the trained model
model = PPO.load("models/robot_walk_ppo")

# Create env but override to GUI mode
env = RobotWalkEnv()
p.disconnect(env.client)  # disconnect the DIRECT client
env.client = p.connect(p.GUI)  # reconnect as GUI


obs, _ = env.reset()
for _ in range(2000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    time.sleep(1./240.)  # match pybullet's default timestep
    if terminated or truncated:
        obs, _ = env.reset()

env.close()