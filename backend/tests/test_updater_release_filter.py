import unittest
from unittest.mock import patch

from updater import _is_audio_release, _latest_audio_release, start_download


class AudioReleaseFilterTests(unittest.TestCase):
    def test_selects_latest_audio_release_instead_of_newer_video_release(self):
        video = {
            "name": "BlackBone Video AI 1.20-ALPHA",
            "assets": [{"name": "BlackBoneVideoAI-Setup-1.2.0.exe"}],
        }
        audio = {
            "name": "BlackBone AI 1.01-ALPHA",
            "assets": [
                {"name": "BlackBoneAI-Installer.exe"},
                {"name": "BlackBoneAI-Installer.zip"},
            ],
        }

        self.assertFalse(_is_audio_release(video))
        self.assertIs(_latest_audio_release([video, audio]), audio)

    def test_ignores_audio_prereleases_for_latest_channel(self):
        prerelease = {
            "name": "BlackBone AI 1.10-ALPHA",
            "prerelease": True,
            "assets": [{"name": "BlackBoneAI-Installer.exe"}],
        }

        self.assertIsNone(_latest_audio_release([prerelease]))

    def test_requires_expected_installer_asset(self):
        release_without_audio_installer = {
            "name": "BlackBone AI 1.10-ALPHA",
            "assets": [{"name": "BlackBoneVideoAI-Setup-1.2.0.exe"}],
        }

        self.assertFalse(_is_audio_release(release_without_audio_installer))

    @patch("updater.check", return_value={"assets": [{"url": "https://example.test/BlackBoneAI-Installer.exe"}]})
    def test_rejects_asset_not_in_audio_release(self, _check):
        result = start_download("https://example.test/BlackBoneVideoAI-Setup.exe")

        self.assertFalse(result["ok"])
        self.assertIn("release audio", result["error"])


if __name__ == "__main__":
    unittest.main()
