import gymnasium as gym
import pybullet as p
import pybullet_data
import numpy as np

class RobotWalkEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.client = p.connect(p.DIRECT)  # use p.GUI for visualization
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        self.max_steps = 500
        self.current_step = 0

        num_joints = 6
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(num_joints,), dtype=np.float32
        )

        self.last_action = np.zeros(self.action_space.shape[0])

    def reset(self, seed=None, options=None):
        p.resetSimulation(self.client)
        p.setGravity(0, 0, -9.8)
        p.loadURDF("plane.urdf")

        self.robot = p.loadURDF(
            "bmo.urdf",
            [0, 0, 0.4],
            flags=p.URDF_USE_SELF_COLLISION
        )

        self.current_step = 0
        self.last_action = np.zeros(self.action_space.shape[0])

        # Increase friction on feet
        num_joints = p.getNumJoints(self.robot)
        for i in range(num_joints):
            info = p.getJointInfo(self.robot, i)
            link_name = info[12].decode("utf-8")
            if "foot" in link_name:
                p.changeDynamics(
                    self.robot, i,
                    lateralFriction=2.0,
                    spinningFriction=0.1,
                    rollingFriction=0.1
                )

        # Let robot settle
        for _ in range(250):
            p.stepSimulation()

        self.prev_pos = p.getBasePositionAndOrientation(self.robot)[0]
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        smooth_action = 0.8 * self.last_action + 0.2 * action
        self.last_action = smooth_action
        self.current_step += 1

        num_joints = p.getNumJoints(self.robot)
        for i in range(num_joints):
            p.setJointMotorControl2(
                self.robot,
                i,
                controlMode=p.POSITION_CONTROL,
                targetPosition=smooth_action[i] * (np.pi / 4),
                force=10
            )

        p.stepSimulation()

        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_fallen()

        if terminated:
            reward -= 10.0

        truncated = self.current_step >= self.max_steps
        return obs, reward, terminated, truncated, {}

    def _get_obs(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        vel, ang_vel = p.getBaseVelocity(self.robot)

        joint_states = p.getJointStates(self.robot, range(p.getNumJoints(self.robot)))
        euler = p.getEulerFromQuaternion(orn)

        joint_pos = [s[0] for s in joint_states]
        joint_vel = [s[1] for s in joint_states]
        joint_torque = [s[3] for s in joint_states]

        return np.array(
            list(euler) +
            list(vel) +
            list(ang_vel) +
            joint_pos +
            joint_vel +
            joint_torque,
            dtype=np.float32
        )

    def _check_self_collision(self):
        contact_points = p.getContactPoints(self.robot, self.robot)
        return len(contact_points) > 0

    def _compute_reward(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        vel, ang_vel = p.getBaseVelocity(self.robot)
        euler = p.getEulerFromQuaternion(orn)

        joint_states = p.getJointStates(self.robot, range(p.getNumJoints(self.robot)))
        joint_pos = np.array([s[0] for s in joint_states])
        joint_vel = np.array([s[1] for s in joint_states])

        # --- CORE REWARD ---
        forward_velocity = -vel[1] * 5.0
        progress_bonus = 1.0 if -vel[1] > 0.1 else 0.0

        # --- STABILITY ---
        lateral_penalty = -3.0 * abs(vel[0])
        roll_penalty = -5.0 * abs(euler[0])
        pitch_penalty = -12.0 * abs(euler[1])
        upright_penalty = roll_penalty + pitch_penalty
        rotation_penalty = -0.5 * abs(ang_vel[2])

        # --- ENERGY ---
        energy_penalty = -0.0001 * np.sum(np.square(self.last_action))

        # --- COLLISION ---
        self_collision_penalty = -2.0 if self._check_self_collision() else 0.0

        # --- SYMMETRY (reduced strength) ---
        hip_symmetry = -1.0 * abs(joint_pos[0] + joint_pos[3])
        knee_symmetry = -1.0 * abs(joint_pos[1] + joint_pos[4])
        ankle_symmetry = -1.0 * abs(joint_pos[2] + joint_pos[5])
        symmetry_penalty = hip_symmetry + knee_symmetry + ankle_symmetry

        # --- HEIGHT ---
        moving = -vel[1] > 0.05
        height_reward = 5.0 * max(0, pos[2] - 0.20) if moving else 0.0

        # --- NEW: JOINT MOVEMENT (prevents stiffness) ---
        movement_reward = 0.05 * np.sum(np.abs(joint_vel))

        # --- NEW: FOOT LIFT (encourages stepping) ---
        foot_heights = []
        for i in range(p.getNumJoints(self.robot)):
            link_name = p.getJointInfo(self.robot, i)[12].decode("utf-8")
            if "foot" in link_name:
                foot_pos = p.getLinkState(self.robot, i)[0]
                foot_heights.append(foot_pos[2])

        foot_lift_reward = 0.5 * sum(max(0, h - 0.05) for h in foot_heights)

        return (
            forward_velocity + progress_bonus +
            lateral_penalty + upright_penalty + rotation_penalty +
            energy_penalty + height_reward + self_collision_penalty +
            symmetry_penalty +
            movement_reward + foot_lift_reward
        )

    def _is_fallen(self):
        pos, _ = p.getBasePositionAndOrientation(self.robot)
        return pos[2] < 0.25

    def close(self):
        p.disconnect(self.client)
