import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


INSTALLER_PATH = Path(__file__).resolve().parents[2] / "installer" / "installer.py"
SPEC = importlib.util.spec_from_file_location("blackbone_installer", INSTALLER_PATH)
installer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(installer)


class CustomerInstallerPayloadTests(unittest.TestCase):
    def test_installer_version_matches_alpha_210(self):
        self.assertEqual(installer.APP_VERSION, "2.10-ALPHA")

    def test_core_requirements_are_found_in_root_or_nested_installer_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nested = root / "installer"
            nested.mkdir()
            nested_requirements = nested / "requirements-core.txt"
            nested_requirements.write_text("fastapi\n", encoding="utf-8")

            with patch.object(installer, "HERE", root):
                self.assertEqual(installer._core_requirements_path(), nested_requirements)

            root_requirements = root / "requirements-core.txt"
            root_requirements.write_text("uvicorn\n", encoding="utf-8")
            with patch.object(installer, "HERE", root):
                self.assertEqual(installer._core_requirements_path(), root_requirements)

    def test_core_requirements_report_missing_manifest(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(installer, "HERE", Path(temp)):
            with self.assertRaisesRegex(FileNotFoundError, "requirements-core.txt"):
                installer._core_requirements_path()

    def test_customer_backend_excludes_owner_license_tools_and_local_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            for name in (
                "main.py",
                "license.py",
                "license_admin.py",
                "license_revoked.json",
                "license_config.json",
                "license.dat",
                "license.txt",
                "issuer.dat",
                "ledger.dat",
                "admin_pw.dat",
                "publish.dat",
                "github.dat",
            ):
                (source / name).write_text("test", encoding="utf-8")
            (source / "models").mkdir()
            (source / "models" / "voice.pth").write_text("model", encoding="utf-8")
            (source / "storage").mkdir()
            (source / "storage" / "history.json").write_text("data", encoding="utf-8")

            installer.copy_customer_backend(source, target)

            self.assertTrue((target / "main.py").is_file())
            self.assertTrue((target / "license.py").is_file())
            self.assertFalse((target / "license_admin.py").exists())
            self.assertFalse((target / "license_revoked.json").exists())
            self.assertFalse((target / "license_config.json").exists())
            self.assertFalse((target / "license.dat").exists())
            self.assertFalse((target / "license.txt").exists())
            self.assertFalse((target / "models").exists())
            self.assertFalse((target / "storage").exists())

    def test_upgrade_cleanup_removes_owner_files_but_preserves_customer_license(self):
        with tempfile.TemporaryDirectory() as temp:
            backend = Path(temp)
            for name in (
                "license_admin.py",
                "license_revoked.json",
                "license_config.json",
                "license.dat",
                "license.txt",
            ):
                (backend / name).write_text("test", encoding="utf-8")

            installer.remove_owner_license_files(backend)

            self.assertFalse((backend / "license_admin.py").exists())
            self.assertFalse((backend / "license_revoked.json").exists())
            self.assertFalse((backend / "license_config.json").exists())
            self.assertTrue((backend / "license.dat").is_file())
            self.assertTrue((backend / "license.txt").is_file())


if __name__ == "__main__":
    unittest.main()
