"""Fetch pinned model, tokenizer and exact demonstrations; never start training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent

def verify_dataset(root):
    manifest = json.loads((ROOT / 'dataset_manifest.json').read_text())
    for name, expected in manifest.items():
        with (root / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise RuntimeError(f'Dataset checksum mismatch: {name}')
    return len(manifest)

def extract_dataset(archive, destination):
    # Only known regular files are accepted; never extract links or arbitrary paths.
    manifest = json.loads((ROOT / 'dataset_manifest.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        if len(members) != len(manifest) or {m.name for m in members} != set(manifest):
            raise RuntimeError('Dataset archive does not match the file manifest')
        for member in members:
            if not member.isfile():
                raise RuntimeError(f'Non-regular archive entry: {member.name}')
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + '.download')
            with tar.extractfile(member) as src, temp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            with temp.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != manifest[member.name]:
                    raise RuntimeError(f'Dataset checksum mismatch: {member.name}')
            temp.replace(target)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-home', type=Path, help='Optional model/data/output root on a different host')
    parser.add_argument('--dataset-archive', type=Path, help='Use a locally downloaded release attachment')
    parser.add_argument('--repo', help='GitHub owner/repository for the dataset release')
    args = parser.parse_args()
    cfg_path = ROOT / 'config.json'
    cfg = json.loads(cfg_path.read_text())
    if args.data_home:
        home = args.data_home.expanduser().resolve()
        requested = dict(pi05_path=str(home/'models/pi0.5_v1_10k_step/pretrained_model'),
                         dataset_root=str(home/'datasets/uma_dual_piper_20261128_merged_lerobot'),
                         stage1_dir=str(home/'pi05-10k-rlt-training/stage1'),
                         stage2_dir=str(home/'pi05-10k-rlt-training/stage2_unused'))
        if (Path(cfg['stage1_dir'])/'last.pt').exists() and any(cfg[k] != v for k,v in requested.items()):
            raise RuntimeError('Existing checkpoint: do not change its training configuration')
        cfg.update(requested)
    from huggingface_hub import snapshot_download
    model = Path(cfg['pi05_path'])
    if not (model/'model.safetensors').is_file():
        if model.name != 'pretrained_model':
            raise ValueError('Model directory must end in pretrained_model')
        print('Downloading pinned pi0.5 checkpoint (about 9.4 GB)...', flush=True)
        snapshot_download('Shumin001/pi0.5_v1_10k_step',
                          revision='9987e8b7a04bc2c6cdccecd791bffd7346a09043',
                          allow_patterns=['pretrained_model/*'], local_dir=model.parent)
    # Probe in an offline child: some Transformers versions query model_info
    # despite local_files_only, unless global offline mode is set before import.
    import sys
    probe = "from lerobot.processor.tokenizer_processor import TokenizerProcessorStep; t=TokenizerProcessorStep(tokenizer_name='google/paligemma-3b-pt-224'); assert t.input_tokenizer.encode('Insert USB')"
    offline = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    result = subprocess.run([sys.executable, '-c', probe], env=offline,
                            capture_output=True, text=True)
    if result.returncode:
        print('Downloading tokenizer. The HF account must have PaliGemma access.', flush=True)
        snapshot_download('google/paligemma-3b-pt-224',
                          revision='35e4f46485b4d07967e7e9935bc3786aad50687c',
                          allow_patterns=['tokenizer*','special_tokens_map.json','added_tokens.json'])
        subprocess.run([sys.executable, '-c', probe], env=offline, check=True)
    dataset = Path(cfg['dataset_root'])
    if not (dataset/'meta/info.json').exists():
        archive = args.dataset_archive
        if archive is None:
            repo = args.repo
            distribution = ROOT/'distribution.json'
            if not repo and distribution.exists():
                repo = json.loads(distribution.read_text())['github_repo']
            if not repo:
                raise RuntimeError('Pass --repo OWNER/REPO or --dataset-archive PATH')
            cache = ROOT/'downloads';cache.mkdir(exist_ok=True)
            import urllib.request
            archive = cache/'uma_dual_piper_merged_stage1.tar'
            url = f'https://github.com/{repo}/releases/download/dataset-v1/{archive.name}'
            if not archive.exists():
                temp = archive.with_suffix('.download')
                with urllib.request.urlopen(url, timeout=120) as src, temp.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                temp.replace(archive)
        extract_dataset(archive,dataset)
    count = verify_dataset(dataset)
    cfg_path.write_text(json.dumps(cfg,indent=2)+'\n')
    print(f'Ready: {count} dataset files verified. Run check.sh, then GPU smoke.', flush=True)

if __name__ == '__main__':
    main()
