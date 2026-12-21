"""Render a few of the demonstrations (what the policy learned from) as a video.

    python make_demo_video.py --episodes 3 --out out/demos.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):  # headless rendering on Linux; macOS/Windows use their own OpenGL
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio
import numpy as np

from evaluate import compose
from expert import plan_episode
from so101_env import SO101PickPlaceEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.008)
    ap.add_argument("--out", type=Path, default=Path("out/demos.mp4"))
    args = ap.parse_args()

    env = SO101PickPlaceEnv(render_cameras=("top", "wrist_cam"))
    frames, shown, seed = [], 0, args.seed_offset - 1
    while shown < args.episodes:
        seed += 1
        i = shown
        ep_frames = []
        obs = env.reset(seed)
        traj = plan_episode(env, np.random.default_rng(seed))
        rng = np.random.default_rng(seed + 7)
        offset = np.zeros(6)
        for a in traj:
            offset[:5] = 0.9 * offset[:5] + rng.normal(0, args.noise, 5)
            obs = env.step(a + offset)
            ep_frames.append(compose(env, obs, f"Demonstration {i + 1} (the teacher)", None, "cameras recorded"))
        if not env.is_success():  # the recorder drops these too
            continue
        frames += ep_frames + [ep_frames[-1]] * 10
        shown += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, fps=20, quality=7, macro_block_size=8)
    print("video:", args.out)


if __name__ == "__main__":
    main()
