"""Stream demonstrations through frozen PI05; no huge embedding cache."""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .backend import Backend
from .contracts import ROLES, load_config
from .upstream import RLTokenDecoder, RLTokenEncoder, model_config


def atomic_save(payload, path):
    path = Path(path)
    temp = path.with_suffix('.pending')
    torch.save(payload, temp)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--accumulate', type=int, default=16)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--resume')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.accumulate, args.save_every) <= 0:
        p.error('All counts must be positive')
    cfg = load_config(args.config)
    started = time.monotonic()
    print(json.dumps({'phase': 'loading_frozen_pi05', 'checkpoint': cfg['pi05_path'],
                      'config': args.config, 'steps': args.steps, 'smoke': args.smoke,
                      'micro_batch': args.batch_size, 'accumulate': args.accumulate}), flush=True)
    out = Path(cfg['stage1_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and (out / 'last.pt').exists() and not args.smoke:
        raise ValueError('Existing stage1 checkpoint: use --resume or a new stage1_dir')
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    backend = Backend(cfg)
    if backend.policy.training or any(p.requires_grad for p in backend.policy.parameters()):
        raise RuntimeError('Stage 1 requires a frozen, evaluation-mode VLA')
    mc = model_config(cfg)
    encoder, decoder = RLTokenEncoder(mc).to(cfg['device']), RLTokenDecoder(mc).to(cfg['device'])
    encoder.requires_grad_(True)
    decoder.requires_grad_(True)
    params = list(encoder.parameters()) + list(decoder.parameters())
    if not all(p.requires_grad for p in params):
        raise RuntimeError('All Token encoder/decoder parameters must be trainable')
    # Rolling atomic checkpoint contains weights and two Adam moment tensors.
    needed = sum(x.numel() * 4 for x in params) * 8 + 2 * 1024**3
    # An existing rolling checkpoint already occupies part of that budget.
    if (out / 'last.pt').exists():
        checkpoint_bytes = sum(x.numel() * 4 for x in params) * 3
        needed -= min((out / 'last.pt').stat().st_size, checkpoint_bytes)
    print(json.dumps({'phase': 'token_initialized', 'parameters': sum(x.numel() for x in params), 'trainable_parameters': sum(x.numel() for x in params if x.requires_grad), 'base_trainable_parameters': sum(x.numel() for x in backend.policy.parameters() if x.requires_grad),
                      'base_identity': backend.identity, 'checkpoint_space_gib': needed / 1024**3,
                      'elapsed_s': time.monotonic()-started}), flush=True)
    if not args.smoke and shutil.disk_usage(out).free < needed:
        raise RuntimeError(f'Need approximately {needed / 1024**3:.1f} GiB free for atomic stage1 saves')
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-5)
    start = 0
    best_loss = float("inf")
    schedule = dict(steps=args.steps, warmup=200, lr=1e-4, effective_batch=args.batch_size*args.accumulate)
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        if saved['base_identity'] != backend.identity or saved['config'] != cfg:
            raise ValueError('Resume must use identical VLA, processors and configuration')
        if saved.get('schedule') != schedule:
            raise ValueError('Resume schedule or effective batch changed')
        best_loss = saved.get('best_validation_loss', float('inf'))
        encoder.load_state_dict(saved['encoder'], strict=True)
        decoder.load_state_dict(saved['decoder'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['step']
        torch.set_rng_state(saved['rng'].cpu())
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        del saved
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(cfg['dataset_repo_id'], root=cfg['dataset_root'], video_backend='pyav')
    # Episode split keeps adjacent video frames out of held-out validation.
    validation_ids = [i for i in range(dataset.num_episodes) if i % 10 == 0]
    episode_column = np.asarray(dataset.hf_dataset['episode_index'])
    train_ids = np.flatnonzero(~np.isin(episode_column, validation_ids)).tolist()
    val_ids = np.flatnonzero(np.isin(episode_column, validation_ids)).tolist()
    if not train_ids or not val_ids:
        raise ValueError('At least two episodes are required for training/validation')
    train = DataLoader(Subset(dataset, train_ids), batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    # Fixed evenly spaced frames within every held-out episode, including endpoints.
    eval_ids = []
    for episode in validation_ids:
        ids = np.flatnonzero(episode_column == episode)
        eval_ids.extend(ids[np.linspace(0, len(ids)-1, min(16, len(ids)), dtype=int)].tolist())
    val = DataLoader(Subset(dataset, eval_ids), batch_size=1, num_workers=0)
    split = dict(validation_episodes=validation_ids, validation_frame_ids=eval_ids,
                 train_frames=len(train_ids), total_frames=len(dataset), seed=42)
    (out/'split.json').write_text(json.dumps(split, indent=2))
    iterator = iter(train)
    print(json.dumps({'phase': 'training', 'train_frames': len(train_ids),
                      'validation_frames': len(val_ids), 'episodes': dataset.num_episodes}), flush=True)

    shapes_logged = False

    def loss_for(batch):
        nonlocal shapes_logged
        inputs = {k: v for k, v in batch.items() if k == 'observation.state' or
                  k in ['observation.images.' + role for role in ROLES]}
        inputs['task'] = [cfg['task']] * len(inputs['observation.state'])
        with torch.no_grad():
            targets, mask = backend.prefix(backend.pre(inputs))
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=str(cfg['device']).startswith('cuda')):
            z = encoder(targets, mask)
            prediction = decoder(z, targets, mask)
            if z.shape != (targets.shape[0], cfg['token_dim']) or prediction.shape != targets.shape:
                raise RuntimeError('Unexpected Token or reconstruction dimensions')
            if not shapes_logged:
                print(json.dumps({'phase': 'tensor_contract', 'targets': list(targets.shape),
                                  'token': list(z.shape), 'prediction': list(prediction.shape),
                                  'base_frozen': True}), flush=True)
                shapes_logged = True
            error = (prediction.float() - targets).square().mean(dim=-1)
            return (error * mask).sum() / mask.sum().clamp_min(1)

    end = start + 1 if args.smoke else args.steps
    for step in range(start + 1, end + 1):
        step_started = time.monotonic()
        encoder.train(); decoder.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(args.accumulate):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train)
                batch = next(iterator)
            loss = loss_for(batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite reconstruction loss')
            (loss / args.accumulate).backward()
            total += float(loss.detach()) / args.accumulate
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        for group in optimizer.param_groups:
            factor = step / 200 if step <= 200 else 0.5 * (1 + math.cos(math.pi * min(1., (step - 201) / max(1, args.steps - 200))))
            group['lr'] = 1e-4 * factor
        optimizer.step()
        if args.smoke and any(p.grad is None for p in params):
            raise RuntimeError('Some Token parameters did not participate in backward')
        if args.smoke and any(p.grad is not None for p in backend.policy.parameters()):
            raise RuntimeError('Frozen VLA unexpectedly received gradients')
        if step == 1 or step % 10 == 0 or args.smoke:
            print(json.dumps({'step': step, 'train_loss': total,
                              'lr': optimizer.param_groups[0]['lr'],
                              'step_s': time.monotonic()-step_started,
                              'elapsed_s': time.monotonic()-started}), flush=True)
        # Verify checkpoint persistence immediately, then use the normal interval.
        if (step == 1 or step % args.save_every == 0 or step == end) and not args.smoke:
            encoder.eval(); decoder.eval()
            with torch.no_grad():
                validation_loss = sum(float(loss_for(b)) for b in val) / len(val)
            if not math.isfinite(validation_loss):
                raise RuntimeError('Non-finite validation loss; checkpoint not saved')
            improved = validation_loss < best_loss
            best_loss = min(best_loss, validation_loss)
            if improved:
                atomic_save({'schema': 2, 'step': step, 'config': cfg,
                             'base_identity': backend.identity, 'encoder': encoder.state_dict(),
                             'decoder': decoder.state_dict(), 'validation_loss': validation_loss,
                             'schedule': schedule, 'split': split}, out/'best.pt')
            atomic_save({'schema': 2, 'step': step, 'config': cfg, 'base_identity': backend.identity,
                         'encoder': encoder.state_dict(), 'decoder': decoder.state_dict(),
                         'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state(),
                         'validation_loss': validation_loss, 'best_validation_loss': best_loss,
                         'schedule': schedule, 'split': split,
                         'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all()}, out / 'last.pt')
            print(json.dumps({'step': step, 'validation_loss': validation_loss, 'best_validation_loss': best_loss, 'best_updated': improved, 'saved': str(out/'last.pt')}), flush=True)


if __name__ == '__main__':
    main()
