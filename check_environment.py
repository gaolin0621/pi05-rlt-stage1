"""CPU-only checks; never instantiate a CUDA model or ROS publisher."""
import hashlib,importlib.metadata as md,json,platform,shutil
from pathlib import Path
import lerobot,torch
from piper_rlt.backend import checkpoint_contract
from piper_rlt.upstream import model_config
root=Path(__file__).resolve().parent
cfg=json.loads((root/'config.json').read_text())
env=json.loads((root/'runtime/environment.json').read_text())
assert platform.python_version_tuple()[:2]==('3','12'), 'Use Python 3.12'
from packaging.version import Version
assert Version(md.version('torch')).base_version == Version(env['packages']['torch']).base_version
assert torch.version.cuda == '12.6', 'Use the CUDA 12.6 Torch build'
for name in ['transformers','numpy','safetensors','datasets']:
    assert md.version(name)==env['packages'][name], f'Runtime version mismatch: {name}'
lr=Path(lerobot.__file__).resolve().parent
assert lr==root/'runtime/source/lerobot', lr
for name,digest in env['lerobot_source_sha256'].items():
    assert hashlib.sha256((lr/name).read_bytes()).hexdigest()==digest, name
base=Path(cfg['pi05_path'])
with (base/'model.safetensors').open('rb') as weights:
    model_digest=hashlib.file_digest(weights,'sha256').hexdigest()
assert model_digest=='a11e1f2602534cc0ba54087976dc5d276e234cf42df196dfa0edf51addad1ff4', 'Unexpected base weights; verify config and dataset before training'
_,identity=checkpoint_contract(base)
mc=model_config(cfg)
assert mc.rlt_hidden_dim==2048 and mc.rlt_encoder_layers==4 and mc.rlt_decoder_layers==4
# Check local tokenizer path without reading or printing any access token.
pre=json.loads((base/'policy_preprocessor.json').read_text())
tokenizer_paths=[]
for s in pre['steps']:
    if 'tokenizer' in s['registry_name']:
        for k,v in s['config'].items():
            if isinstance(v,str) and v.startswith('/'):
                assert Path(v).exists(), f'Missing tokenizer resource: {v}'
                tokenizer_paths.append(v)
from lerobot.processor.tokenizer_processor import TokenizerProcessorStep
for step in pre['steps']:
    if step['registry_name']=='tokenizer_processor':
        tokenizer = TokenizerProcessorStep(**step['config'])
        assert tokenizer.input_tokenizer.encode('Insert USB')
out=Path(cfg['stage1_dir']);ancestor=out
while not ancestor.exists():ancestor=ancestor.parent
result=dict(base_identity=identity,checkpoint=str(base),runtime_source=str(lr),
            free_output_gib=shutil.disk_usage(ancestor).free/1024**3,
            tokenizer_paths=tokenizer_paths,torch_cuda_available=torch.cuda.is_available(),
            full_parameter_token_training=True,frozen_pi05=True,motor_commands=0)
(root/'runs').mkdir(exist_ok=True)
(root/'runs/environment_check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
