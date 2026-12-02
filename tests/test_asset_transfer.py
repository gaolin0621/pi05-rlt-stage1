import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import prepare_assets

class AssetTransferTest(unittest.TestCase):
    def test_roundtrip_and_checksum_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b'demonstration contents'
            manifest = {'meta/info.json': hashlib.sha256(data).hexdigest()}
            (root/'dataset_manifest.json').write_text(json.dumps(manifest))
            archive = root/'dataset.tar'
            for content,valid in [(data,True),(b'corrupted',False)]:
                with tarfile.open(archive,'w') as tar:
                    info=tarfile.TarInfo('meta/info.json');info.size=len(content)
                    tar.addfile(info,io.BytesIO(content))
                with patch.object(prepare_assets,'ROOT',root):
                    if valid:
                        prepare_assets.extract_dataset(archive,root/'output')
                        self.assertEqual(prepare_assets.verify_dataset(root/'output'),1)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'checksum mismatch'):
                            prepare_assets.extract_dataset(archive,root/'output')
                        self.assertEqual((root/'output/meta/info.json').read_bytes(),data)

    def test_unexpected_path_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'dataset_manifest.json').write_text(json.dumps({'meta/info.json':'unused'}))
            archive=root/'dataset.tar'
            with tarfile.open(archive,'w') as tar:
                info=tarfile.TarInfo('../outside');info.size=1
                tar.addfile(info,io.BytesIO(b'x'))
            with patch.object(prepare_assets,'ROOT',root):
                with self.assertRaisesRegex(RuntimeError,'file manifest'):
                    prepare_assets.extract_dataset(archive,root/'output')
            self.assertFalse((root/'outside').exists())

if __name__=='__main__':
    unittest.main()
