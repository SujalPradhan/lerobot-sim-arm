"""Train a LeRobot ACT policy on the recorded demos (CPU is fine).

Two input setups:
  --inputs vision : the two cameras (scene + wrist) and the arm's joint readings.
                    This is the setup you'd use on a real SO-101.
  --inputs state  : joint readings plus the cube's true pose from the simulator.
                    Much faster to train; useful as a quick sanity check.

    python train.py --inputs vision --steps 20000 --out runs/act_vision
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from lerobot.configs.types import FeatureType, NormalizationMode
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.utils.feature_utils import dataset_to_policy_features

VISION_INPUTS = ["observation.state", "observation.images.top", "observation.images.wrist"]
STATE_INPUTS = ["observation.state", "observation.environment_state"]


def build_config(meta: LeRobotDatasetMetadata, inputs: str, args) -> ACTConfig:
    feats = dataset_to_policy_features(meta.features)
    keep = VISION_INPUTS if inputs == "vision" else STATE_INPUTS
    return ACTConfig(
        input_features={k: feats[k] for k in keep},
        output_features={k: v for k, v in feats.items() if v.type is FeatureType.ACTION},
        device=args.device,
        push_to_hub=False,
        # Small enough to train on a laptop CPU in an hour or two.
        chunk_size=args.chunk,  # predict the next `chunk` joint targets (50 = 2.5 s at 20 fps)
        n_action_steps=args.exec_steps,  # execute this many before predicting again
        dim_model=256,
        dim_feedforward=1024,
        n_heads=8,
        n_encoder_layers=3,
        n_decoder_layers=1,
        latent_dim=32,
        # torchvision's ImageNet weights are not reachable from every machine; train the ResNet-18 from scratch.
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if args.pretrained_backbone else None,
        optimizer_lr=args.lr,
        optimizer_lr_backbone=args.lr,
        # ACT's default only normalizes images, joint states and actions. Without "ENV" the cube pose
        # goes in raw (a few cm of variation), the network barely notices it, and the arm reaches for
        # the average cube position. This one line was the difference between ~20% and a working policy.
        normalization_mapping={
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ENV": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/so101_pick_place"))
    ap.add_argument("--inputs", choices=["vision", "state"], default="vision")
    ap.add_argument("--episodes", type=int, default=None, help="use only the first N demos")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--exec-steps", type=int, default=25)
    ap.add_argument("--pretrained-backbone", action="store_true",
                    help="start the ResNet-18 from ImageNet weights (needs to download them from pytorch.org)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(0)
    meta = LeRobotDatasetMetadata("local/so101_pick_place", root=args.data)
    cfg = build_config(meta, args.inputs, args)
    episodes = list(range(args.episodes)) if args.episodes else None
    dataset = LeRobotDataset(
        "local/so101_pick_place",
        root=args.data,
        episodes=episodes,
        delta_timestamps=resolve_delta_timestamps(cfg, meta),
    )
    print(f"{dataset.num_episodes} demos, {dataset.num_frames} frames, inputs={list(cfg.input_features)}")

    policy = make_policy(cfg, ds_meta=meta)
    pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"ACT policy with {n_params / 1e6:.1f}M parameters")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
        persistent_workers=args.workers > 0,
    )
    optim = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr, weight_decay=1e-4)
    camera_keys = [k for k in cfg.input_features if k.startswith("observation.images")]

    args.out.mkdir(parents=True, exist_ok=True)
    log = []
    policy.train()
    step, t0 = 0, time.time()
    while step < args.steps:
        for batch in loader:
            for k in camera_keys:
                if batch[k].dtype == torch.uint8:
                    batch[k] = batch[k].float() / 255.0
            batch = pre(batch)
            loss, info = policy(batch)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            optim.step()
            step += 1
            if step % 100 == 0:
                el = time.time() - t0
                row = {"step": step, "loss": round(loss.item(), 4), "minutes": round(el / 60, 1)}
                row.update({k: round(float(v), 4) for k, v in info.items() if isinstance(v, (int, float))})
                log.append(row)
                print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == args.steps:
                ck = args.out / f"step_{step:06d}"
                policy.save_pretrained(ck)
                pre.save_pretrained(ck)
                post.save_pretrained(ck)
                (args.out / "train_log.json").write_text(json.dumps(log, indent=1))
            if step >= args.steps:
                break
    total = (time.time() - t0) / 60
    (args.out / "summary.json").write_text(
        json.dumps({"steps": step, "minutes": round(total, 1), "demos": dataset.num_episodes,
                    "frames": dataset.num_frames, "inputs": args.inputs, "params_m": round(n_params / 1e6, 1)}, indent=1)
    )
    print(f"done in {total:.1f} min")


if __name__ == "__main__":
    main()
