"""Piper wire contract; deliberately independent of ROS, Torch and LeRobot."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROLES = ('front', 'left_wrist', 'right_wrist')
NAMES = [n for side in ('left', 'right') for n in
         ([f'{side}_joint_{i}' for i in range(1, 7)] + [f'{side}_gripper_width_m'])]
JOINT_MASK = np.array([True] * 6 + [False] + [True] * 6 + [False])
PROTOCOL = 'piper-rlt-block-v1'


def array(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{name}: expected finite {shape}, got {value.shape}')
    return value


class ActionCodec:
    """All rows in a block share the observation anchor; grippers stay absolute."""
    def __init__(self, action_q01, action_q99, state_q01, state_q99):
        self.a0 = array(action_q01, (14,), 'action q01')
        self.s0 = array(state_q01, (14,), 'state q01')
        self.ad = array(action_q99, (14,), 'action q99') - self.a0
        self.sd = array(state_q99, (14,), 'state q99') - self.s0
        if np.any(self.ad < 0) or np.any(self.sd < 0):
            raise ValueError('Reversed quantiles')
        self.constant_actions = self.ad == 0
        self.ad = np.where(self.ad == 0, 1e-8, self.ad)
        self.sd = np.where(self.sd == 0, 1e-8, self.sd)

    def state(self, state):
        return 2 * (array(state, (14,), 'state') - self.s0) / self.sd - 1

    def encode(self, absolute, anchor):
        absolute = np.asarray(absolute, dtype=np.float32)
        absolute = array(absolute, (len(absolute), 14), 'absolute actions').copy()
        anchor = array(anchor, (14,), 'anchor')
        absolute[:, JOINT_MASK] -= anchor[JOINT_MASK]
        return 2 * (absolute - self.a0) / self.ad - 1

    def decode(self, normalized, anchor):
        normalized = np.asarray(normalized, dtype=np.float32)
        normalized = array(normalized, (len(normalized), 14), 'normalized actions')
        anchor = array(anchor, (14,), 'anchor')
        absolute = (normalized + 1) * self.ad / 2 + self.a0
        absolute[:, JOINT_MASK] += anchor[JOINT_MASK]
        return absolute

    def canonical(self, normalized, anchor):
        # Constant quantiles use epsilon in LeRobot. At a nonzero physical
        # target, float32 may erase epsilon-scale variations; train the critic
        # on the representation of the actual command, not fictitious motion.
        return self.encode(self.decode(normalized, anchor), anchor)


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg['fps'] != 15 or cfg['action_names'] != NAMES:
        raise ValueError('This adapter requires the trained 15 Hz dual-Piper ordering')
    if not 1 <= cfg['horizon'] <= 50:
        raise ValueError('horizon must be 1..50')
    if cfg.get('transport') != 'block':
        raise ValueError('Only acknowledged block transport is validated for RL')
    for key in ('request_timeout_s', 'max_episode_blocks', 'batch_size', 'updates_per_episode'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if not 0 < cfg['discount'] <= 1 or not 0 < cfg['target_tau'] <= 1:
        raise ValueError('Invalid discount/target_tau')
    return cfg


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_receipt(receipt, actions, fps, horizon):
    """Reject partial/reordered/late chunks instead of fabricating replay actions."""
    executed = array(receipt['actions'], (horizon, 14), 'executed actions')
    planned = array(actions, (horizon, 14), 'planned actions')
    if not np.allclose(executed, planned, rtol=0, atol=1e-6):
        raise ValueError('Execution differs from issued block; discard interrupted episode')
    times = array(receipt['times'], (horizon,), 'execution times')
    if horizon > 1 and (np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 2 / fps)):
        raise ValueError('Missed or non-monotonic control ticks')
    elapsed = float(receipt['elapsed_s'])
    if not math.isfinite(elapsed) or elapsed < horizon / fps * 0.8 or elapsed > 120:
        raise ValueError('Invalid transition duration')
    return executed, elapsed


def guarded_block(actions, state, lower, upper, max_step):
    actions = array(actions, (len(actions), 14), 'actions')
    state = array(state, (14,), 'state')
    # Commands and codec are float32. Compare limits in that same precision;
    # float32(0.1) is slightly greater than the float64 literal 0.1.
    lower = array(lower, (14,), 'lower bounds')
    upper = array(upper, (14,), 'upper bounds')
    max_step = array(max_step, (14,), 'per-step limits')
    invalid = (actions < lower) | (actions > upper)
    if np.any(invalid):
        details = []
        for column in np.flatnonzero(invalid.any(axis=0)):
            excess = np.maximum(lower[column] - actions[:, column], actions[:, column] - upper[column])
            row = int(np.argmax(excess))
            unit = 'rad' if JOINT_MASK[column] else 'm'
            details.append(f'{NAMES[column]} step={row} target={actions[row, column]:.9f} '
                           f'range=[{lower[column]:.9f}, {upper[column]:.9f}] '
                           f'excess={excess[row]:.9f} {unit}')
        raise ValueError('Action exceeds joint or gripper limits: ' + '; '.join(details))
    differences = np.diff(np.vstack([state, actions]), axis=0)
    if np.any(np.abs(differences) > max_step):
        row, column = np.unravel_index(np.argmax(np.abs(differences) / max_step), differences.shape)
        raise ValueError(f'Action exceeds per-step limit; entire block rejected: '
                         f'{NAMES[column]} step={row} change={differences[row, column]:.9f} '
                         f'limit={max_step[column]:.9f}')
    return actions
