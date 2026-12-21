"""Record N demonstrations of the pick-and-place task into a local LeRobotDataset.

The dataset has the same layout LeRobot uses for a real SO-101 (`lerobot-record`):
joint readings as `observation.state`, joint targets as `action`, and camera
streams as `observation.images.*`, so the same training command works on both.

    python record_demos.py --episodes 50 --out data/so101_pick_place
"""

from __future__ import annotations

import argparse
import os
import sys
import shutil
from pathlib import Path

if sys.platform.startswith("linux"):  # headless rendering on Linux; macOS/Windows use their own OpenGL
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from expert import plan_episode
from so101_env import FPS, JOINTS, SO101PickPlaceEnv

TASK = "Pick up the red cube and place it on the green pad."


def features(h: int, w: int) -> dict:
    img = {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]},
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (5,),
            "names": ["cube_x", "cube_y", "cube_z", "cube_sin4yaw", "cube_cos4yaw"],
        },
        "observation.images.top": img,
        "observation.images.wrist": img,
        "action": {"dtype": "float32", "shape": (6,), "names": [f"{j}.pos" for j in JOINTS]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("data/so101_pick_place"))
    ap.add_argument("--seed-offset", type=int, default=1000, help="demo seeds start here; eval uses 0..")
    ap.add_argument("--noise", type=float, default=0.008, help="std of the per-step noise kick (rad)")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--width", type=int, default=128)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    env = SO101PickPlaceEnv(image_size=(args.height, args.width), render_cameras=("top", "wrist_cam"))
    ds = LeRobotDataset.create(
        repo_id="local/so101_pick_place",
        fps=FPS,
        features=features(args.height, args.width),
        root=args.out,
        robot_type="so101_follower",
        use_videos=False,  # PNG frames: quicker to write and to read when training on a CPU
    )

    kept, seed = 0, args.seed_offset
    while kept < args.episodes:
        obs = env.reset(seed)
        traj = plan_episode(env, np.random.default_rng(seed))
        frames = []
        # DART-style noise: the arm is nudged off the demo path (smooth random offsets on the joint
        # targets), while the recorded label stays the clean target. The policy then also sees
        # "slightly off" states paired with the action that brings it back, which makes it far less
        # likely to drift when it runs on its own.
        rng = np.random.default_rng(seed + 7)
        offset = np.zeros(6)
        for action in traj:
            offset[:5] = 0.9 * offset[:5] + rng.normal(0, args.noise, 5)
            frames.append(
                {
                    "observation.state": obs["state"],
                    "observation.environment_state": obs["env_state"],
                    "observation.images.top": obs["top"],
                    "observation.images.wrist": obs["wrist_cam"],
                    "action": action.astype(np.float32),
                    "task": TASK,
                }
            )
            obs = env.step(action + offset)
        seed += 1
        if not env.is_success():  # keep only good demos, as you would with a human operator
            print(f"seed {seed - 1}: demo failed, skipped")
            continue
        for f in frames:
            ds.add_frame(f)
        ds.save_episode()
        kept += 1
        print(f"episode {kept}/{args.episodes} saved ({len(frames)} frames)")

    ds.finalize()
    print("dataset at", args.out.resolve())


if __name__ == "__main__":
    main()
