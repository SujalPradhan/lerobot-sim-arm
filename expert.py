"""Scripted 'demonstrator' for the pick-and-place task.

In a real lab the demos come from a person moving the SO-101 leader arm. In sim we
stand in for that person with a simple planner: it reads the cube's true pose,
plans a few Cartesian waypoints (above cube, down, close, lift, over pad, down,
open, up) and turns them into joint targets with inverse kinematics.

The learned policy never sees this code. It only sees the recorded joint targets,
camera images and joint readings, the same data a teleoperated demo would give.
"""

from __future__ import annotations

import mujoco
import numpy as np

from so101_env import CUBE_HALF, HOME_QPOS, SO101PickPlaceEnv

GRIP_OPEN = 1.0
GRIP_CLOSED = -0.15
# Cube centre expressed in the gripper site frame when grasped (site x axis = approach direction,
# site z axis = closing direction; the fixed jaw sits at z = -0.02).
GRASP_OFFSET = np.array([-0.004, 0.0, -0.0075])
ARM = slice(0, 5)


def desired_rotation(psi: float) -> np.ndarray:
    """Gripper pointing straight down, with the jaws closing along the horizontal direction psi."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class IK:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.lo = model.jnt_range[:5, 0]
        self.hi = model.jnt_range[:5, 1]

    def solve(self, grasp_point: np.ndarray, psi: float, q_seed: np.ndarray, iters: int = 60) -> np.ndarray:
        m, d = self.model, self.data
        Rd = desired_rotation(psi)
        site_target = grasp_point - Rd @ GRASP_OFFSET
        q = q_seed.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:6] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[self.site]
            R = d.site_xmat[self.site].reshape(3, 3)
            e_pos = site_target - p
            e_rot = 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))
            err = np.concatenate([e_pos, 0.3 * e_rot])
            if np.linalg.norm(e_pos) < 5e-4 and np.linalg.norm(e_rot) < 1e-2:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, ARM], 0.3 * jacr[:, ARM]])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)
            q[ARM] = np.clip(q[ARM] + dq, self.lo, self.hi)
        return q


def min_jerk(t: np.ndarray) -> np.ndarray:
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def plan_episode(env: SO101PickPlaceEnv, rng: np.random.Generator | None = None) -> np.ndarray:
    """Return a (T, 6) array of joint targets that picks the cube and places it on the pad."""
    rng = rng or np.random.default_rng()
    ik = IK(env.model)
    cube = env.cube_pos
    yaw = env.cube_yaw
    tx, ty = env.target_xy

    # Jaws close across two cube faces. psi changes smoothly with the cube's yaw, which keeps the
    # mapping easy to learn (an earlier version picked "the nearest face" and that jump confused the policy).
    psi_pick = yaw + np.pi / 2
    psi_place = psi_pick + wrap(np.arctan2(ty, tx) - np.arctan2(cube[1], cube[0]))

    # A consistent demonstrator: same heights and speed every time, like a practised operator.
    hover, lift, speed = 0.07, 0.09, 1.0
    g = CUBE_HALF  # grasp height = cube centre

    # (grasp point xyz, psi, gripper, duration seconds)
    waypoints = [
        ([cube[0], cube[1], g + hover], psi_pick, GRIP_OPEN, 1.6),  # move above the cube (joint space)
        ([cube[0], cube[1], g], psi_pick, GRIP_OPEN, 1.0),  # descend
        ([cube[0], cube[1], g], psi_pick, GRIP_CLOSED, 0.6),  # close
        ([cube[0], cube[1], g + lift], psi_pick, GRIP_CLOSED, 0.9),  # lift
        ([tx, ty, g + lift], psi_place, GRIP_CLOSED, 1.4),  # carry over the pad
        ([tx, ty, g + 0.004], psi_place, GRIP_CLOSED, 0.9),  # lower
        ([tx, ty, g + 0.004], psi_place, GRIP_OPEN, 0.5),  # release
        ([tx, ty, g + 0.08], psi_place, GRIP_OPEN, 0.8),  # back off
    ]

    fps = 1.0 / (env.n_substeps * env.model.opt.timestep)
    q_prev = HOME_QPOS.copy()
    traj = []
    # Pre-solve the first waypoint and move there in joint space (orientation changes a lot from home).
    q_first = ik.solve(np.array(waypoints[0][0]), waypoints[0][1], q_prev, iters=300)
    n = int(round(waypoints[0][3] * speed * fps))
    for s in min_jerk(np.linspace(0, 1, n + 1)[1:]):
        q = q_prev + s * (q_first - q_prev)
        q[5] = GRIP_OPEN
        traj.append(q)
    q_prev = q_first.copy()
    q_prev[5] = GRIP_OPEN
    prev_pt, prev_psi, prev_grip = np.array(waypoints[0][0]), waypoints[0][1], GRIP_OPEN

    for pt, psi, grip, dur in waypoints[1:]:
        pt = np.array(pt)
        n = max(1, int(round(dur * speed * fps)))
        for s in min_jerk(np.linspace(0, 1, n + 1)[1:]):
            p = prev_pt + s * (pt - prev_pt)
            ps = prev_psi + s * wrap(psi - prev_psi)
            q = ik.solve(p, ps, q_prev)
            q[5] = prev_grip + s * (grip - prev_grip)
            traj.append(q.copy())
            q_prev = q
        prev_pt, prev_psi, prev_grip = pt, psi, grip

    # hold the final pose briefly
    traj += [traj[-1].copy()] * int(0.5 * fps)
    return np.array(traj)
