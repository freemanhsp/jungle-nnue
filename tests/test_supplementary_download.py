"""Acquisition checks do not contact websites or infer training eligibility."""
from pathlib import Path
import tempfile
import unittest

from jungle_nnue.data.supplementary_download import Collector, chapters, chapter_moves, digest, save_json


class SupplementaryDownloadTests(unittest.TestCase):
    def test_cached_bytes_are_verified_before_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root / 'raw').mkdir()
            url = 'https://example.org/data'
            raw = b'original'
            (root / 'raw/source.bin').write_bytes(raw)
            save_json(root / 'acquisition.json', {'resources': {url: {'http_status': 200, 'complete': True,
                'path': 'raw/source.bin', 'bytes': len(raw), 'sha256': digest(raw)}}, 'summaries': {}})
            c = Collector(root, max_bytes=100, max_requests=1, delay=1, timeout=1)
            self.assertEqual(c.fetch('test', url), raw)
            self.assertEqual(c.requests, 0)
            (root / 'raw/source.bin').write_bytes(b'altered!')
            with self.assertRaises(ValueError): c.fetch('test', url)

    def test_chapter_discovery_rejects_other_sites_studies_and_duplicates(self):
        raw = b'<a href="/study/4UhOMlsE/a">a</a><a href="/study/4UhOMlsE/a">again</a><a href="https://evil.test/study/4UhOMlsE/b">external</a><a href="/study/other/c">other</a>'
        self.assertEqual(chapters(raw, '4UhOMlsE'), ['https://mistboard.com/study/4UhOMlsE/a'])
        self.assertEqual(chapter_moves(b'<h2>Moves</h2><ol><li>a1-a2</li><li>e7xf7</li></ol>'), ['a1a2', 'e7f7'])
        with self.assertRaises(ValueError):
            chapter_moves(b'<h2>Moves</h2><ol><li>a1-a2 or a1-b1</li></ol>')


if __name__ == '__main__':
    unittest.main()
