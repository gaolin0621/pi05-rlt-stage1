"""Read-only cloud preflight: file identity, schema and sampled video decoding."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from piper_rlt.contracts import load_config, NAMES, ROLES

cfg = load_config('config.json')
root = Path(cfg['dataset_root'])
manifest = json.loads(Path('dataset_manifest.json').read_text())
for name, expected in manifest.items():
    h = hashlib.sha256()
    with (root/name).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise RuntimeError('Dataset SHA256 mismatch: '+name)
print(json.dumps({'sha256_verified_files':len(manifest)}),flush=True)
info = json.loads((root/'meta/info.json').read_text())
assert info['fps'] == cfg['fps']
for key in ('observation.state', 'action'):
    assert info['features'][key]['shape'] == [14]
    assert info['features'][key]['names'] == NAMES
for role in ROLES:
    assert info['features']['observation.images.'+role]['shape'] == [480,640,3]
tasks = pd.read_parquet(root/'meta/tasks.parquet')
assert cfg['task'] in tasks.index.tolist(), repr(tasks)
dataset = LeRobotDataset(cfg['dataset_repo_id'], root=str(root), video_backend='pyav')
assert len(dataset) == info['total_frames']
assert dataset.num_episodes == info['total_episodes']
eps = np.asarray(dataset.hf_dataset['episode_index'])
assert sorted(np.unique(eps).tolist()) == list(range(dataset.num_episodes))
val = [i for i in range(dataset.num_episodes) if i%10 == 0]
train_frames = int((~np.isin(eps,val)).sum())
for idx in [0, len(dataset)//2, len(dataset)-1]:
    item=dataset[idx]
    for role in ROLES:
        img=item['observation.images.'+role]
        assert tuple(img.shape)==(3,480,640)
        assert np.isfinite(img.numpy()).all()
    assert item['task']==cfg['task']
report=dict(sha256_verified_files=len(manifest),frames=len(dataset),episodes=dataset.num_episodes,
            train_frames=train_frames,validation_frames=len(dataset)-train_frames,
            validation_episodes=val,decoded_frame_indices=[0,len(dataset)//2,len(dataset)-1],
            camera_roles=list(ROLES),motor_commands=0)
Path('runs').mkdir(exist_ok=True)
Path('runs/data_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
