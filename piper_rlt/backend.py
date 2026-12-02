"""Frozen 0.5.1 PI05 backend, using the checkpoint's own preprocessing."""
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .contracts import ActionCodec, NAMES, ROLES, array, digest


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_contract(path):
    path = Path(path).resolve()
    cfg = json.loads((path / 'config.json').read_text())
    if (cfg.get('type') != 'pi05' or not cfg.get('use_relative_actions')
            or cfg.get('action_feature_names') != NAMES
            or cfg['output_features']['action']['shape'] != [14]
            or cfg.get('chunk_size') != 50):
        raise ValueError('Requires the 14D relative dual-Piper PI05 checkpoint')
    for role in ROLES:
        if cfg['input_features'].get('observation.images.' + role, {}).get('shape') != [3, 480, 640]:
            raise ValueError('Checkpoint camera contract mismatch: ' + role)
    pre = json.loads((path / 'policy_preprocessor.json').read_text())
    relative = [s for s in pre['steps'] if s['registry_name'] == 'delta_actions_processor']
    if (len(relative) != 1 or relative[0]['config'].get('enabled') is not True
            or relative[0]['config'].get('action_names') != NAMES
            or relative[0]['config'].get('exclude_joints') not in (
                ['gripper'], ['left_gripper_width_m', 'right_gripper_width_m'])):
        raise ValueError('Unexpected relative-action processor')
    norm = [s for s in pre['steps'] if s['registry_name'] == 'normalizer_processor']
    if len(norm) != 1 or norm[0]['config']['norm_map'].get('ACTION') != 'QUANTILES':
        raise ValueError('Requires checkpoint action quantiles')
    if norm[0]['config']['norm_map'].get('STATE') != 'QUANTILES':
        raise ValueError('Requires checkpoint state quantiles')
    weights = load_file(str(path / norm[0]['state_file']))
    codec = ActionCodec(*(weights[k].numpy() for k in (
        'action.q01', 'action.q99', 'observation.state.q01', 'observation.state.q99')))
    # Bind to actual weights and processor contents, not a mutable "last" path.
    files = {'config.json', 'model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json'}
    for filename in ('policy_preprocessor.json', 'policy_postprocessor.json'):
        for step in json.loads((path / filename).read_text())['steps']:
            if 'state_file' in step:
                files.add(step['state_file'])
    identity = digest({name: file_hash(path / name) for name in sorted(files)})
    return codec, identity


class Backend:
    def __init__(self, cfg, rtc=False):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from lerobot.policies.factory import make_pre_post_processors
        self.device = cfg['device']
        self.codec, self.identity = checkpoint_contract(cfg['pi05_path'])
        pc = PreTrainedConfig.from_pretrained(cfg['pi05_path'])
        pc.device, pc.compile_model, pc.rtc_config = self.device, False, None
        if rtc:
            from lerobot.policies.rtc.configuration_rtc import RTCConfig
            pc.rtc_config = RTCConfig(enabled=True, execution_horizon=24)
        self.policy = PI05Policy.from_pretrained(cfg['pi05_path'], config=pc, strict=True).to(self.device)
        self.policy.eval().requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(pc, cfg['pi05_path'])
        self.cfg = cfg

    def wire_batch(self, data):
        state = array(data['state'], (14,), 'state')
        if data.get('task') != self.cfg['task']:
            raise ValueError('Task must match the Token training task')
        batch = {'observation.state': torch.from_numpy(state).unsqueeze(0), 'task': [data['task']]}
        for role in ROLES:
            raw = base64.b64decode(data['images'][role], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                if image.size != (640, 480):
                    raise ValueError('Expected 640x480 image for ' + role)
                rgb = np.asarray(image.convert('RGB')).copy()
            batch['observation.images.' + role] = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
        return batch

    @torch.no_grad()
    def prefix(self, processed):
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        model = self.policy.model
        images, image_masks = self.policy._preprocess_images(processed)
        tokens = processed[OBS_LANGUAGE_TOKENS]
        embeddings, valid, attention = model.embed_prefix(
            images, image_masks, tokens, processed[OBS_LANGUAGE_ATTENTION_MASK])
        dtype = model.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        embeddings = embeddings.to(dtype)
        # Match PI05.sample_actions: its additive mask is float32 while queries
        # can be BF16. The installed Transformers SDPA path rejects that pair.
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = 'eager'
        (hidden, _), _ = model.paligemma_with_expert.forward(
            attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(valid, attention)),
            position_ids=torch.cumsum(valid, dim=1) - 1,
            inputs_embeds=[embeddings, None], past_key_values=None, use_cache=False)
        n_images = embeddings.shape[1] - tokens.shape[1]
        return hidden[:, :n_images].float(), valid[:, :n_images].bool()

    @torch.no_grad()
    def observe(self, data, encoder):
        processed = self.pre(self.wire_batch(data))
        hidden, mask = self.prefix(processed)
        z = encoder(hidden, mask).float()
        reference = self.policy.predict_action_chunk(processed, num_steps=self.cfg['denoise_steps'])
        reference = reference[:, :self.cfg['horizon'], :14].float()
        canonical = self.codec.canonical(reference[0].cpu().numpy(), data['state'])
        return {
            'z': z[0].cpu(),
            'state': torch.from_numpy(self.codec.state(data['state'])),
            'reference': torch.from_numpy(canonical),
            'anchor': array(data['state'], (14,), 'anchor'),
        }

    @torch.no_grad()
    def observe_rtc(self, data, encoder, previous, delay, horizon):
        batch = self.wire_batch(data)
        batch['action'] = torch.tensor([previous], dtype=torch.float32)
        processed = self.pre(batch)
        hidden, mask = self.prefix(processed)
        z = encoder(hidden, mask).float()
        raw = self.policy.predict_action_chunk(processed, num_steps=self.cfg['denoise_steps'],
            prev_chunk_left_over=processed['action'], inference_delay=delay,
            execution_horizon=delay)
        reference = raw[0, delay:delay+horizon, :14].float().cpu().numpy()
        return {'z': z[0].cpu(), 'state': torch.from_numpy(self.codec.state(data['state'])),
                'reference': torch.from_numpy(self.codec.canonical(reference, data['state'])),
                'anchor': array(data['state'], (14,), 'anchor')}
