"""Compare all embedded browser wells and settings with the live Python model."""
import unittest

from tools.sync_web_landscape import PAGES, landscape_script


class WebLandscapeTests(unittest.TestCase):
    def test_standalone_pages_use_current_python_landscape(self):
        expected = landscape_script()
        for name in ('index.html', 'deploy.html'):
            with self.subTest(page=name):
                text = (PAGES / name).read_text(encoding='utf-8')
                self.assertEqual(text.count(expected), 1, 'Run python -m tools.sync_web_landscape')
