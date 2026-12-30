import unittest
from pathlib import Path
from unittest.mock import patch

import setup_local


class DownloadTests(unittest.TestCase):
    @patch("setup_local.sp.check_call")
    def test_reject_unknown_sources(self, run):
        for url in ("file:///model", "http://example.com/model", "https://example.com/model"):
            with self.assertRaises(ValueError):
                setup_local.download_model(url, Path("model.download"))
        run.assert_not_called()

    @patch("setup_local.sp.check_call")
    def test_model_downloads_require_https_including_redirects(self, run):
        for url in (
            setup_local.MODEL_URL,
            setup_local.DETAIL_URL,
            *(item[1] for item in setup_local.EXTRA_UPSCALERS),
        ):
            setup_local.download_model(url, Path("model.download"))
            command = run.call_args.args[0]
            self.assertEqual(command[1], "--disable")
            self.assertEqual(command[-1], url)
            for option in ("--proto", "--proto-redir"):
                self.assertEqual(command[command.index(option) + 1], "=https")
