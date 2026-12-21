"""
Unit tests for scripts/audit_dependencies.py verifying requirement parsing,
version specifier evaluation, importlib.metadata auditing, JSON/Markdown/freeze
export, zero-emoji compliance, and CLI exit behavior.

Assigned for Week 10 Task 10.11 (Issue #253) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.audit_dependencies import (
    audit_environment,
    canonicalize_package_name,
    export_audit_reports,
    main as audit_main,
    parse_requirements_lines,
    render_markdown_report,
    version_satisfies_specifier,
)
from scripts.run_quality_checks import EMOJI_PATTERN


class TestAuditDependencies(unittest.TestCase):
    """Test suite verifying package parsing, auditing, and report export."""

    def test_parse_requirements_comments_extras_markers_and_categories(self) -> None:
        """Verify comments, directives, extras, markers, and domain tags parse cleanly."""
        lines = [
            "# Core comment",
            "",
            "-r other_reqs.txt",
            "pandas>=2.0.0  # inline comment",
            "Scikit_Learn>=1.3.0",
            "uvicorn[standard]>=0.23.0; python_version >= '3.10'",
            "opentelemetry-api>=1.44.0,<1.46.0",
            "matplotlib",
            "custom-pkg==1.2.3",
        ]
        parsed = parse_requirements_lines(lines)
        self.assertEqual(len(parsed), 6)
        self.assertEqual(parsed[0].canonical_name, "pandas")
        self.assertEqual(parsed[0].category, "data")
        self.assertEqual(parsed[0].specifier, ">=2.0.0")

        self.assertEqual(parsed[1].canonical_name, "scikit-learn")
        self.assertEqual(parsed[1].category, "ml")

        self.assertEqual(parsed[2].canonical_name, "uvicorn")
        self.assertEqual(parsed[2].category, "web_api")
        self.assertEqual(parsed[2].specifier, ">=0.23.0")

        self.assertEqual(parsed[3].canonical_name, "opentelemetry-api")
        self.assertEqual(parsed[3].specifier, ">=1.44.0,<1.46.0")

        self.assertEqual(parsed[4].category, "visualization")
        self.assertEqual(parsed[4].specifier, "")

        self.assertEqual(parsed[5].category, "other")
        self.assertEqual(canonicalize_package_name("My.Pkg_Name"), "my-pkg-name")

    def test_version_satisfies_specifier_edge_cases(self) -> None:
        """Verify compound, compatible-release, pre-release, and post-release comparisons."""
        cases = [
            ("1.45.0", ">=1.44.0,<1.46.0", True),
            ("1.46.0", ">=1.44.0,<1.46.0", False),
            ("1.43.9", ">=1.44.0,<1.46.0", False),
            ("2.0.0rc1", ">=2.0.0", False),
            ("1.24.0.post1", ">=1.24.0", True),
            ("1.4.5", "~=1.4.2", True),
            ("1.5.0", "~=1.4.2", False),
            ("2.1.0", "==2.1.0", True),
            ("2.1.0", "!=2.1.0", False),
            ("3.0.0", "", True),
        ]
        for installed, spec, expected in cases:
            with self.subTest(installed=installed, spec=spec):
                ok, _ = version_satisfies_specifier(installed, spec)
                self.assertEqual(ok, expected)

    def test_audit_environment_reports_pass_mismatch_and_missing(self) -> None:
        """Verify status classification and summary counts via mocked importlib.metadata."""
        fake_versions = {
            "pandas": "2.2.2",
            "opentelemetry-api": "1.47.0",  # violates <1.46.0
            "matplotlib": "3.8.4",
        }

        def fake_version(name: str) -> str:
            if name in fake_versions:
                return fake_versions[name]
            raise importlib.metadata.PackageNotFoundError(name)

        with tempfile.TemporaryDirectory() as tmp_dir:
            req_file = Path(tmp_dir) / "requirements.txt"
            req_file.write_text(
                "\n".join([
                    "pandas>=2.0.0",
                    "opentelemetry-api>=1.44.0,<1.46.0",
                    "xgboost>=2.0.0",
                ]),
                encoding="utf-8",
            )
            with mock.patch("scripts.audit_dependencies.importlib.metadata.version", side_effect=fake_version):
                report = audit_environment(
                    requirements_path=req_file,
                    supplementary_packages=("matplotlib",),
                )

        summary = report["summary"]
        self.assertEqual(summary["total_required"], 3)
        self.assertEqual(summary["installed_count"], 2)
        self.assertEqual(summary["passed_count"], 1)
        self.assertEqual(summary["mismatch_count"], 1)
        self.assertEqual(summary["missing_count"], 1)
        self.assertEqual(summary["supplementary_installed"], 1)
        self.assertFalse(summary["all_required_satisfied"])

        statuses = {p["canonical_name"]: p["status"] for p in report["packages"]}
        self.assertEqual(statuses["pandas"], "PASS")
        self.assertEqual(statuses["opentelemetry-api"], "VERSION_MISMATCH")
        self.assertEqual(statuses["xgboost"], "MISSING")
        self.assertIn("pandas==2.2.2", report["freeze_lines"])
        self.assertIn("matplotlib==3.8.4", report["freeze_lines"])

    def test_export_reports_zero_emoji_and_cli_fail_on_missing(self) -> None:
        """Verify JSON/Markdown/freeze export, zero emojis, real requirements, and CLI exit code."""
        real_report = audit_environment()
        categories = {
            p["category"]
            for p in real_report["packages"] + real_report["supplementary_packages"]
        }
        for domain in ("data", "ml", "visualization", "web_api"):
            self.assertIn(domain, categories)

        md_text = render_markdown_report(real_report)
        self.assertIsNone(EMOJI_PATTERN.search(md_text), "Audit Markdown report must contain zero emojis")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            json_path = tmp_root / "nested" / "audit.json"
            md_path = tmp_root / "nested" / "audit.md"
            freeze_path = tmp_root / "nested" / "freeze.txt"

            written = export_audit_reports(
                real_report,
                output_json=json_path,
                output_md=md_path,
                freeze_output=freeze_path,
            )
            self.assertTrue(written["json_path"].is_file())
            self.assertTrue(written["md_path"].is_file())
            self.assertTrue(written["freeze_path"].is_file())

            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["summary"]["total_required"], real_report["summary"]["total_required"])

            # Verify --fail-on-missing exits 1 when a required package is absent
            missing_req = tmp_root / "missing.txt"
            missing_req.write_text("definitely-nonexistent-package-xyz>=1.0.0\n", encoding="utf-8")
            exit_code = audit_main([
                "--requirements",
                str(missing_req),
                "--output-json",
                str(tmp_root / "miss.json"),
                "--output-md",
                str(tmp_root / "miss.md"),
                "--fail-on-missing",
                "--quiet",
            ])
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
