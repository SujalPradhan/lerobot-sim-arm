"""A small MuJoCo pick-and-place task for the SO-101 arm.

The arm is driven exactly like the real SO-101 in LeRobot: every step the policy
sends 6 joint position targets (5 arm joints + gripper) in radians, and the
servos (position actuators) track them.

Task: pick up the red cube (random position and rotation each episode) and put
it on the green pad.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):  # headless rendering on Linux; macOS/Windows use their own OpenGL
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco
import numpy as np

ASSETS = Path(__file__).parent / "assets"
SCENE = ASSETS / "so101" / "pick_place_scene.xml"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 20  # policy / recording rate (sim runs at 200 Hz, 10 physics steps per action)
CUBE_HALF = 0.0125

# Where the cube can spawn (metres, robot base at the origin, +x is in front of the arm).
CUBE_X = (0.17, 0.27)
CUBE_Y = (-0.14, 0.02)
CUBE_YAW = (-np.pi / 9, np.pi / 9)  # +/- 20 degrees

# A comfortable starting pose (arm raised, gripper open).
HOME_QPOS = np.array([0.0, -1.0, 0.9, 1.2, 1.57, 1.0])


class SO101PickPlaceEnv:
    def __init__(self, image_size: tuple[int, int] = (96, 128), render_cameras=("top", "wrist_cam")):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.n_substeps = int(round(1.0 / FPS / self.model.opt.timestep))
        self.image_size = image_size
        self.render_cameras = tuple(render_cameras)
        self._renderer = None
        self._video_renderer = None
        self.rng = np.random.default_rng()
        self.cube_qadr = self.model.jnt_qposadr[self.model.joint("cube_joint").id]
        self.target_xy = self.data.body("target").xpos[:2].copy()
        mujoco.mj_forward(self.model, self.data)
        self.target_xy = self.data.body("target").xpos[:2].copy()

    # ------------------------------------------------------------------ basics
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = HOME_QPOS
        self.data.ctrl[:6] = HOME_QPOS
        x = self.rng.uniform(*CUBE_X)
        y = self.rng.uniform(*CUBE_Y)
        # Cube roughly faces the robot, then turned by up to +/-20 degrees.
        yaw = np.arctan2(y, x) + self.rng.uniform(*CUBE_YAW)
        a = self.cube_qadr
        self.data.qpos[a : a + 3] = [x, y, CUBE_HALF]
        self.data.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        # let everything settle for a moment
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        lo, hi = self.model.actuator_ctrlrange[:6].T
        self.data.ctrl[:6] = np.clip(action, lo, hi)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    # ------------------------------------------------------------ observations
    @property
    def qpos(self) -> np.ndarray:
        return self.data.qpos[:6].copy()

    @property
    def cube_pos(self) -> np.ndarray:
        return self.data.body("cube").xpos.copy()

    @property
    def cube_yaw(self) -> float:
        w, x, y, z = self.data.body("cube").xquat
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def env_state(self) -> np.ndarray:
        """Cube position plus its yaw. A cube looks the same every 90 degrees, so yaw is encoded as sin/cos of 4*yaw."""
        p = self.cube_pos
        yaw = self.cube_yaw
        return np.array([p[0], p[1], p[2], np.sin(4 * yaw), np.cos(4 * yaw)], dtype=np.float32)

    def render(self, camera: str, size: tuple[int, int] | None = None) -> np.ndarray:
        h, w = size or self.image_size
        if self._renderer is None or self._renderer.height != h or self._renderer.width != w:
            self._renderer = mujoco.Renderer(self.model, h, w)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def get_obs(self) -> dict:
        obs = {
            "state": self.qpos.astype(np.float32),
            "env_state": self.env_state(),
        }
        for cam in self.render_cameras:
            obs[cam] = self.render(cam)
        return obs

    # ----------------------------------------------------------------- success
    def is_success(self) -> bool:
        p = self.cube_pos
        on_pad = np.linalg.norm(p[:2] - self.target_xy) < 0.035
        resting = p[2] < CUBE_HALF + 0.006
        return bool(on_pad and resting)
