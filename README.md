# SO-101 arm learns pick-and-place from demonstrations (LeRobot, simulation)

A simulated SO-101 arm (the same open-source arm LeRobot sells kits for) watches 50 recorded
demonstrations of "pick up the red cube and put it on the green pad", then does it on its own,
for cube positions it has never seen. Everything runs on a CPU. No robot, no GPU, no purchase.

**Watch the demo:** https://sujalpradhan.github.io/lerobot-sim-arm/ (90-second narrated video, results and write-up)

- `media/robot_arm_explainer.mp4`: the 90-second narrated overview (Kokoro-82M voiceover).
- `media/policy_vision.mp4`: the trained policy doing the task from its cameras, 6 tries on new cube spots.
  Overall it succeeded on 45 of 50 new spots (per-try results in `results/eval_vision.json`).
- `media/demos.mp4`: three of the demonstrations it learned from.
- `results/`: per-try test results for every policy in the write-up.
- `WRITEUP.md`: how it works, numbers, what was hard, and how it carries over to a real SO-101.

## What's in here

| File | What it does |
|---|---|
| `assets/so101/` | SO-101 model from MuJoCo Menagerie (Apache-2.0) plus `pick_place_scene.xml` (table, cube, pad, cameras) |
| `so101_env.py` | The simulator: send 6 joint targets per step (20 Hz), get joint readings and two camera images |
| `expert.py` | Scripted demonstrator that stands in for a person moving the leader arm |
| `record_demos.py` | Records demos into a standard `LeRobotDataset` (same layout as `lerobot-record` on a real arm) |
| `train.py` | Trains LeRobot's ACT policy on the dataset (CPU) |
| `evaluate.py` | Runs a trained policy on unseen cube positions, reports success rate, renders a video |
| `make_demo_video.py` | Renders a few demonstrations |
| `make_explainer_video.py` | Builds the narrated overview video (Kokoro TTS via `kokoro-onnx`) |
| `index.html` | The demo page served by GitHub Pages |

## Run it (Mac M-series, Linux or Windows; no GPU needed)

```bash
# 1. Python 3.12 environment
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install "lerobot[dataset,training]==0.7.1" mujoco imageio imageio-ffmpeg

# 2. Record 50 demos (~15 min)
python record_demos.py --episodes 50 --out data/so101_pick_place

# 3. Train. Camera policy: ~1 h on 3 CPU cores (6,000 steps; more steps overfit, see WRITEUP.md).
#    Cube-position policy (quick check): ~30 min on 1 CPU core.
python train.py --inputs vision --steps 6000 --out runs/act_vision
python train.py --inputs state  --steps 6000 --out runs/act_state

# 4. Test on 50 cube positions it never saw, and make a video of the first 6 tries
python evaluate.py --ckpt runs/act_vision/step_006000 --episodes 50 --video out/policy_vision.mp4

# Optional: watch the demonstrations
python make_demo_video.py --episodes 3 --out out/demos.mp4
```

Notes:
- Rendering: on headless Linux you need EGL (`apt install libegl1`); the scripts switch to it by themselves.
  macOS and Windows use their normal OpenGL, nothing to set.
- On an M-series Mac you can try the Apple GPU with `--device mps` on `train.py`; it should be much faster
  than the CPU (not tested here, this was built on a Linux CPU machine).
- `train.py` trains the image encoder from scratch because the machine this was built on couldn't download
  torchvision's ImageNet weights. On a normal internet connection, add `--pretrained-backbone`;
  it usually learns faster.
- The recorded dataset and trained checkpoints are not in this repo (about 200 MB). Recording takes about
  15 minutes and training about an hour, with the commands above.
- To push the recorded dataset or a policy to the Hugging Face Hub later, use the standard LeRobot
  `push_to_hub` methods. Nothing here was uploaded anywhere.
