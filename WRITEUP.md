# Teaching a simulated SO-101 arm by demonstration: write-up

**In one line:** after watching 50 demonstrations, a LeRobot ACT policy picks up a cube and places it on a
target pad by itself, for cube positions it never saw. Using only the two cameras plus its joint readings,
it succeeds 45 times out of 50 (90%). A quick version that is given the cube's position directly also succeeds 45 of 50.
All training ran on a CPU.

## What the demo shows

- **Robot:** the SO-101 arm, using the official MuJoCo model (MuJoCo Menagerie, Apache-2.0). It is derived from The
  Robot Studio's own model of the kit: same 5 joints plus gripper and same joint limits, with a modelled
  version of its STS3215 servos.
- **Task:** a 2.5 cm cube starts somewhere in a 10 x 16 cm area in front of the arm, turned up to 20 degrees.
  The arm has to grasp it, carry it and set it down on a 7 cm green pad.
- **Control:** exactly like the real arm in LeRobot. 20 times a second the policy sends 6 joint targets
  (in radians) and the servos follow them. On the real arm those same 6 numbers come from the leader arm
  when you teleoperate.
- **What the policy sees:** an angled scene camera and the wrist camera (96 x 128 pixels each), plus
  the 6 joint readings.

## How it works

1. **Demonstrations.** A scripted "teacher" plays the part of a person moving the leader arm. It reads the cube's
   position, plans 8 waypoints (above the cube, down, close, lift, over the pad, down, open, back up) and
   turns them into joint targets with inverse kinematics. Each demo is about 8 seconds. While recording,
   the arm is nudged slightly off the teacher's path with small random offsets, but the recorded action stays
   the teacher's clean target. That way the data also shows how to get back on track after a small mistake.
   Demos where the teacher itself failed were thrown away (50 kept out of 63 tries).
2. **Dataset.** Saved as a standard `LeRobotDataset`, the same format `lerobot-record` writes on a real
   arm: 50 episodes, 8,200 frames, camera frames, joint readings and joint targets.
3. **Policy: ACT (Action Chunking with Transformers).** This is LeRobot's default for the SO-101. Given the
   current images and joints, it predicts the next 50 joint targets (2.5 s) at once. The arm runs the first 25,
   then the policy looks again and predicts a fresh chunk. Predicting a whole stretch of motion at once is what
   keeps the arm from hesitating or drifting from one step to the next.
4. **Testing.** The trained policy runs alone in the simulator on 50 cube placements that none of the
   demos used. It counts as a success when the cube is resting on the pad at the end.

## Numbers

| | Camera policy (scene + wrist + joints) | Cube-position policy (quick check) |
|---|---|---|
| Demos | 50 (8,200 frames) | 50 |
| Model size | 17.9M parameters (ResNet-18 image encoder + transformer) | 6.6M parameters |
| Training | 6,000 steps, 57 min on 3 CPU cores | 6,000 steps, 28 min on 1 CPU thread |
| Success on 50 new cube placements | **45 / 50 (90%)** | **45 / 50 (90%)** |
| Picked the cube up at all | 45 / 50 | 47 / 50 |

How many demos it needs (cube-position policy, 6,000 steps each; the 10- and 25-demo versions were tested on
the first 30 test spots to save time):

| Demos | Success |
|---|---|
| 10 | 13 / 30 (43%) |
| 25 | 23 / 30 (77%) |
| 50 | 45 / 50 (90%) |


Choosing the checkpoint: the camera policy was trained for 12,000 steps (109 min) with a snapshot every
3,000. On 20 separate cube spots (not the 50 test spots) the snapshots scored 16, 13 and 12 out of 20 at
6,000, 9,000 and 12,000 steps. With only 50 demos it starts memorising them past about an hour of training,
so the 6,000-step snapshot is the one used. The 5 misses on the test spots are listed in `out/eval_vision.json`.

Recording the 50 demos took about 15 minutes. One full attempt by the trained policy takes about 7 seconds
of simulated time.

The cube-position policy is a shortcut: it's told exactly where the cube is, which a real robot doesn't
know without a separate tracker. The camera policy is the one that carries over to real hardware.

## What was hard

1. **No downloads from Hugging Face or PyTorch on the build machine.** LeRobot's ready-made sim datasets
   and the ImageNet starting weights for the camera encoder couldn't be fetched. So the demos were recorded
   here, and the image encoder (ResNet-18) learned from scratch. That turned out fine for a clean sim scene.
2. **The first policy never touched the cube (0 of 10).** The demos varied speed and height at random, and
   the teacher sometimes flipped its grip by 90 degrees depending on how the cube was turned. A small model
   can't tell those apart, so it averaged them. Making the teacher consistent (same speed and heights every
   time, and a grip angle that changes smoothly with the cube) fixed most of that.
3. **"Copycat" behaviour.** With short chunks (1 s) the policy mostly learned "keep moving the way the arm
   is already moving" and ignored where the cube was. Longer chunks (2.5 s) force it to plan from the
   cube's position at the start of each move.
4. **A one-line setting that broke the quick-check policy.** ACT's default settings scale images, joints and
   actions but leave the cube-position input unscaled. Raw cube coordinates vary by only a few centimetres,
   so the network effectively ignored them and reached for the average cube position (2 or 3 successes out of 10).
   Adding that input to the scaling list took it to 90%. Worth knowing for any extra sensor you add to ACT.
5. **More training made the camera policy worse.** Past 6,000 steps it scored lower on new cube spots
   (16 of 20, then 13, then 12), a sign it was memorising the 50 demos. Keeping a few held-out cube spots to
   pick the snapshot mattered. On a real arm the equivalent is testing a couple of checkpoints on the robot.
6. **CPU limits.** Each camera training step takes about half a second on 3 CPU cores. Running two jobs at once
   on all 4 cores slowed both by about five times, so jobs had to be spread out carefully.

## Carrying it over to a real SO-101

The pieces line up one to one, which is the point of building it this way:

| In this sim | On the real SO-101 |
|---|---|
| Scripted teacher | You move the leader arm (`lerobot-teleoperate`, `lerobot-record`) |
| `record_demos.py` writes a `LeRobotDataset` | `lerobot-record` writes the same format |
| 6 joint targets at 20 Hz | 6 joint targets from the leader arm, usually at 30 Hz |
| Scene camera + wrist camera | Two USB cameras (one on the wrist mount in the SO-101 kit) |
| `train.py` (ACT) | `lerobot-train --policy.type=act` on the recorded dataset |
| `evaluate.py` | `lerobot-record` with `--policy.path=...` to run the trained policy on the arm |

What to expect when moving to hardware:
- **Demos:** 50 human demos of one simple task is the usual starting point in LeRobot's own SO-101 guides,
  so the numbers here are realistic. Plan roughly 30 to 60 minutes of recording.
- **Training:** on a real dataset with 640 x 480 cameras, train on a GPU or an M-series Mac's GPU, or rent one
  for an hour. ImageNet starting weights help a lot with real camera images.
- **What gets harder:** lighting changes, camera placement, the cube's real friction, and human demos being
  less consistent than a script. Point 2 above is the lesson: steady, repeatable demos matter more than
  having many of them.
- **What sim can still do for you:** try a new task or camera layout here first, and keep the sim as a cheap
  test bench. The next step up is training in sim and fine-tuning on a handful of real demos.
