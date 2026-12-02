"""Expose only the upstream RLT package alongside installed LeRobot 0.5.1.

Do not put the bundled LeRobot 0.6 source tree on PYTHONPATH: that would replace
the user's working model implementation and checkpoint processors.
"""
from pathlib import Path
import inspect
import lerobot.policies

_vendor = str(Path(__file__).resolve().parents[1] / 'lerobot/src/lerobot/policies')
if _vendor not in lerobot.policies.__path__:
    lerobot.policies.__path__.append(_vendor)

from lerobot.policies.pi05_rlt.configuration_pi05_rlt import PI05RLTConfig
from lerobot.policies.pi05_rlt.modeling_pi05_rlt import (
    RLTokenEncoder, RLTokenDecoder, RLTChunkActor, RLTTwinCritic,
)

if Path(inspect.getfile(RLTokenEncoder)).resolve().parent != Path(_vendor) / 'pi05_rlt':
    raise RuntimeError('A different installed pi05_rlt package shadowed the pinned source')


def model_config(cfg):
    return PI05RLTConfig(
        device=cfg.get('device', 'cuda'), state_dim=cfg.get('state_dim', 14), action_dim=14,
        max_state_dim=max(32, cfg.get('state_dim', 14)),
        action_feature_names=cfg['action_names'], n_action_steps_rl=cfg['horizon'],
        action_stride=1, vlm_hidden_dim=2048,
        rlt_hidden_dim=cfg['token_dim'], rlt_encoder_layers=cfg['encoder_layers'],
        rlt_decoder_layers=cfg['decoder_layers'], rlt_num_heads=8,
        actor_hidden_dim=256, actor_num_layers=3,
        critic_hidden_dim=256, critic_num_layers=3,
        policy_fixed_std=cfg['exploration_std'],
    )
