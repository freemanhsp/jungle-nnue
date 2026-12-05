"""Cross-device import, launch, and development-store isolation risks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from jungle_nnue.data.cuda_label_dev import bind_development
from jungle_nnue.data.label_dev_bundle import import_bundle
from jungle_nnue.data.label_store import LabelStore
from jungle_nnue.data.standard_teacher import native_command


class CudaDevelopmentTests(unittest.TestCase):
    def test_failed_import_never_publishes_or_writes_outside_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, expected in (('../escaped', None), ('payload', '0' * 64)):
                archive = root / 'input.zip'
                payload = b'changed data'
                manifest = {'schema': 'jungle-label-dev-bundle-v1',
                    'files': [{'path': name, 'bytes': len(payload),
                               'sha256': expected or hashlib.sha256(payload).hexdigest()}]}
                with zipfile.ZipFile(archive, 'w') as source:
                    source.writestr('manifest.json', json.dumps(manifest))
                    source.writestr(name, payload)
                with self.assertRaises(ValueError):
                    import_bundle(archive, root / 'published')
                self.assertFalse((root / 'published').exists())
                self.assertFalse((root / 'escaped').exists())
                self.assertEqual({p.name for p in root.iterdir()}, {'input.zip'})

    def test_native_launch_preserves_mac_and_omits_opencl_tuner_for_cuda(self):
        with patch('jungle_nnue.data.standard_teacher.assets', return_value=({}, Path('/weights'))):
            root, binary, folder = Path('/project'), Path('/binary'), Path('/run')
            mac = native_command(root, {}, binary, folder)
            cuda = native_command(root, {'backend': 'cuda'}, binary, folder)
        self.assertEqual(mac, ['/binary', '--gpu', '/weights/b10c384nbt.bin.gz',
                               '/weights/opencl-default-fp32.txt', '/run/local-cache'])
        self.assertEqual(cuda[3], '')
        self.assertEqual(cuda[:3] + cuda[4:], mac[:3] + mac[4:])

    def test_development_store_rejects_production_and_changed_bundle_or_teacher(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'manifest.json').write_text('{}')
            with LabelStore(root / 'development.sqlite3') as store:
                bind_development(store, root, {'backend': 'cuda', 'precision': 'fp32'})
                with self.assertRaises(ValueError):
                    bind_development(store, root, {'backend': 'cuda', 'precision': 'fp16'})
                (root / 'manifest.json').write_text('{"changed":true}')
                with self.assertRaises(ValueError):
                    bind_development(store, root, {'backend': 'cuda', 'precision': 'fp32'})
            with LabelStore(root / 'production.sqlite3') as store:
                store.enqueue({'id': 'production', 'initial': {}, 'moves': [], 'mode': 'root', 'visits': 64},
                    {'backend': 'mac'}, {'source': 'old', 'source_game_id': 'game', 'candidate_id': 'candidate'},
                    role='train', group_id='group')
                with self.assertRaises(ValueError):
                    bind_development(store, root, {'backend': 'cuda'})


if __name__ == '__main__':
    unittest.main()
