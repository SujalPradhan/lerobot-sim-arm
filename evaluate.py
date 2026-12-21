"""Run a trained policy in the simulator on cube positions it never saw, and record a video.

    python evaluate.py --ckpt runs/act_vision/step_020000 --episodes 50 --video-episodes 6 --video out/vision.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if sys.platform.startswith("linux"):  # headless rendering on Linux; macOS/Windows use their own OpenGL
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import imageio
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from PIL import Image, ImageDraw, ImageFont

from so101_env import CUBE_HALF, SO101PickPlaceEnv

MAX_STEPS = 220  # 11 s; the demos take 7.5-9 s


def to_batch(obs: dict, keys: list[str]) -> dict:
    b = {}
    for k in keys:
        if k == "observation.state":
            b[k] = torch.from_numpy(obs["state"]).unsqueeze(0)
        elif k == "observation.environment_state":
            b[k] = torch.from_numpy(obs["env_state"]).unsqueeze(0)
        elif k.startswith("observation.images."):
            cam = {"top": "top", "wrist": "wrist_cam"}[k.split(".")[-1]]
            img = torch.from_numpy(obs[cam]).permute(2, 0, 1).float() / 255.0
            b[k] = img.unsqueeze(0)
    return b


def font(size: int):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose(env: SO101PickPlaceEnv, obs: dict, caption: str, status: str | None, cam_label: str = "policy's cameras") -> np.ndarray:
    """Big 3/4 view, with the two camera images the policy actually sees in the corner."""
    main = Image.fromarray(env.render("front", (480, 640)))
    draw = ImageDraw.Draw(main)
    x, y = 640 - 2 * 136 - 6, 480 - 96 - 10
    for i, cam in enumerate(["top", "wrist_cam"]):
        thumb = Image.fromarray(obs[cam] if cam in obs else env.render(cam)).resize((128, 96))
        main.paste(thumb, (x + i * 136, y))
        draw.rectangle([x + i * 136 - 1, y - 1, x + i * 136 + 128, y + 96], outline=(255, 255, 255), width=2)
    draw.text((x, y - 22), cam_label, fill=(255, 255, 255), font=font(15))
    draw.text((14, 12), caption, fill=(255, 255, 255), font=font(20))
    if status:
        color = (40, 200, 90) if status.startswith("Success") else (230, 80, 60)
        draw.text((14, 444), status, fill=color, font=font(24))
    return np.asarray(main)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=0, help="demo seeds start at 1000, so these are unseen")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--video-episodes", type=int, default=6)
    ap.add_argument("--title", default="SO-101 in sim, policy learned from demos")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-action-steps", type=int, default=None, help="actions to run from each predicted chunk")
    ap.add_argument("--temporal-ensemble", type=float, default=None,
                    help="ACT temporal ensembling coefficient (e.g. 0.01): predict every step and blend chunks")
    args = ap.parse_args()

    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    if args.temporal_ensemble is not None:
        cfg.temporal_ensemble_coeff = args.temporal_ensemble
        cfg.n_action_steps = 1
    elif args.n_action_steps is not None:
        cfg.n_action_steps = args.n_action_steps
    policy = ACTPolicy.from_pretrained(args.ckpt, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt)
    keys = list(policy.config.input_features)
    env = SO101PickPlaceEnv(render_cameras=("top", "wrist_cam"))

    uses_cameras = any(k.startswith("observation.images") for k in keys)
    cam_label = "policy's cameras" if uses_cameras else "cameras (not used here)"
    results, frames = [], []
    t0 = time.time()
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        obs = env.reset(seed)
        policy.reset()
        start_cube = env.cube_pos
        max_h, success_step = 0.0, None
        record = args.video is not None and ep < args.video_episodes
        for t in range(MAX_STEPS):
            with torch.inference_mode():
                action = post(policy.select_action(pre(to_batch(obs, keys))))
            obs = env.step(action.squeeze(0).numpy())
            max_h = max(max_h, env.cube_pos[2] - CUBE_HALF)
            if success_step is None and env.is_success() and obs["state"][5] > 0.5:
                success_step = t
            if record:
                frames.append(compose(env, obs, f"{args.title}  |  try {ep + 1}", None, cam_label))
            if success_step is not None and t > success_step + 15:
                break
        ok = env.is_success()
        results.append({"seed": seed, "success": ok, "picked_up": bool(max_h > 0.03),
                        "seconds": round((t + 1) / 20, 1), "cube_start": start_cube[:2].round(3).tolist()})
        print(json.dumps(results[-1]), flush=True)
        if record:
            status = "Success: cube placed on the pad" if ok else "Missed"
            frames += [compose(env, obs, f"{args.title}  |  try {ep + 1}", status, cam_label)] * 20

    n_ok = sum(r["success"] for r in results)
    summary = {
        "checkpoint": str(args.ckpt),
        "n_action_steps": cfg.n_action_steps,
        "temporal_ensemble_coeff": cfg.temporal_ensemble_coeff,
        "episodes": len(results),
        "success_rate": round(n_ok / len(results), 3),
        "pickup_rate": round(sum(r["picked_up"] for r in results) / len(results), 3),
        "minutes": round((time.time() - t0) / 60, 1),
        "results": results,
    }
    print(f"success {n_ok}/{len(results)}")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=1))
    if frames:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=20, quality=7, macro_block_size=8)
        print("video:", args.video)


if __name__ == "__main__":
    main()
