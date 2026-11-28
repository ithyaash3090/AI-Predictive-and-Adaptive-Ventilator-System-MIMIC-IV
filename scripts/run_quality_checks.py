"""
Local and CI Quality Assurance Check Runner for MIMIC-IV Ventilator System.

This script executes all pre-pull-request and CI validation checks:
1. Python syntax compilation across all repository Python source files.
2. Zero-emoji compliance check across source code, markdown, and config files.
3. Multi-script system verification suite (verify_setup, verify_data_paths, verify_web_assets).
4. Full automated unit test suite execution (unittest discover).

Usage:
    python scripts/run_quality_checks.py
"""

from __future__ import annotations

import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Emoji Unicode pattern covering emoticons, dingbats, pictographs, and transport symbols
EMOJI_PATTERN = re.compile(
    r"["
    r"\U0001F600-\U0001F64F"  # Emoticons
    r"\U0001F300-\U0001F5FF"  # Misc Symbols & Pictographs
    r"\U0001F680-\U0001F6FF"  # Transport & Map Symbols
    r"\U0001F700-\U0001F77F"  # Alchemical Symbols
    r"\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
    r"\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
    r"\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
    r"\U0001FA00-\U0001FA6F"  # Chess Symbols
    r"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    r"\u2600-\u26FF"          # Misc Symbols (e.g. warning signs)
    r"\u2700-\u27BF"          # Dingbats (e.g. checkmarks)
    r"]",
    flags=re.UNICODE
)

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "outputs"
}

CHECKED_EXTENSIONS = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".json",
    ".html",
    ".css",
    ".js",
    ".sh"
}


def check_python_syntax() -> Tuple[bool, str]:
    """Compiles all Python files in the repo to verify syntax integrity."""
    py_files = []
    for directory in ["src", "scripts", "tests"]:
        target_dir = PROJECT_ROOT / directory
        if target_dir.exists():
            py_files.extend(list(target_dir.rglob("*.py")))

    failed_files = []
    for py_file in py_files:
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            failed_files.append((str(py_file), str(exc)))

    if failed_files:
        msg = f"Syntax errors detected in {len(failed_files)} file(s):\n"
        for fpath, err in failed_files:
            msg += f"  - {fpath}: {err}\n"
        return False, msg

    return True, f"Verified syntax of {len(py_files)} Python source files without errors."


def check_zero_emoji_compliance() -> Tuple[bool, str]:
    """Scans repository text files to enforce zero-emoji policy."""
    violations: List[Tuple[str, int, str]] = []

    for root, dirs, files in os.walk(PROJECT_ROOT):
        # Exclude ignored directories in-place
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]

        for file_name in files:
            file_path = Path(root) / file_name
            if file_path.suffix.lower() not in CHECKED_EXTENSIONS:
                continue

            # Skip generated artifact/binary files
            if "outputs" in file_path.parts:
                continue

            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line_num, line in enumerate(f, 1):
                        matches = EMOJI_PATTERN.findall(line)
                        if matches:
                            clean_snippet = line.strip()[:60]
                            rel_path = file_path.relative_to(PROJECT_ROOT)
                            violations.append((str(rel_path), line_num, f"Matches: {matches} in: {clean_snippet}"))
            except Exception as e:
                return False, f"Failed reading {file_path}: {e}"

    if violations:
        msg = f"Zero-emoji policy violations found in {len(violations)} instance(s):\n"
        for path, line_no, detail in violations:
            msg += f"  - {path}:{line_no} -> {detail}\n"
        msg += "Please eliminate all emoji characters to maintain a strict technical standard."
        return False, msg

    return True, "Verified 0 emoji occurrences across all repository source and documentation files."


def check_verification_suites() -> Tuple[bool, str]:
    """Runs scripts/verify_all.py to validate environment, dataset paths, and web assets."""
    script_path = PROJECT_ROOT / "scripts" / "verify_all.py"
    if not script_path.exists():
        return False, "scripts/verify_all.py does not exist."

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT
    )

    if proc.returncode != 0:
        err_msg = proc.stdout + "\n" + proc.stderr
        return False, f"verify_all.py exited with code {proc.returncode}:\n{err_msg}"

    return True, "All system verification suites (setup, dataset paths, web assets) passed."


def check_unit_tests() -> Tuple[bool, str]:
    """Executes full unit test suite using unittest discover."""
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT
    )

    if proc.returncode != 0:
        err_msg = proc.stdout + "\n" + proc.stderr
        return False, f"Unit test suite failed with code {proc.returncode}:\n{err_msg}"

    # Extract test count summary line from output
    summary_line = ""
    for line in proc.stderr.splitlines():
        if "Ran " in line and "tests in" in line:
            summary_line = line.strip()
            break

    details = summary_line if summary_line else "All unit tests completed successfully."
    return True, f"Unit tests passed: {details}"


def check_performance_budget() -> Tuple[bool, str]:
    """Runs scripts/check_performance_budget.py to enforce safety and latency budgets."""
    script_path = PROJECT_ROOT / "scripts" / "check_performance_budget.py"
    if not script_path.exists():
        return False, "scripts/check_performance_budget.py does not exist."

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT
    )

    if proc.returncode != 0:
        err_msg = proc.stdout + "\n" + proc.stderr
        return False, f"check_performance_budget.py failed with code {proc.returncode}:\n{err_msg}"

    return True, "All clinical safety, latency, model quality, and storage budgets passed."


def run_all_quality_checks() -> bool:
    """Executes all quality checks and prints structured report."""
    print("=" * 70)
    print("MIMIC-IV VENTILATOR SYSTEM - QUALITY ASSURANCE & CI PRE-FLIGHT CHECK")
    print("=" * 70)
    print("Executing comprehensive pre-PR verification pipeline...\n")

    checks = [
        ("Python Syntax Compilation", check_python_syntax),
        ("Zero-Emoji Policy Compliance", check_zero_emoji_compliance),
        ("System Verification Suites", check_verification_suites),
        ("Full Unit Test Suite", check_unit_tests),
        ("Performance & Clinical Safety Budget", check_performance_budget),
    ]

    results = []
    overall_success = True

    for idx, (check_name, check_fn) in enumerate(checks, 1):
        print(f"[{idx}/{len(checks)}] Running: {check_name}...")
        success, message = check_fn()
        status_tag = "[PASS]" if success else "[FAIL]"
        print(f"    {status_tag} {message}\n")
        results.append((check_name, success, message))
        if not success:
            overall_success = False

    print("=" * 70)
    print("QUALITY CHECK SUMMARY")
    print("=" * 70)
    for check_name, success, message in results:
        status_tag = "[PASS]" if success else "[FAIL]"
        print(f"  {status_tag:<8} {check_name}")

    print("=" * 70)
    if overall_success:
        print("[SUCCESS] All quality assurance checks passed cleanly!")
        print("Ready for branch push and pull request submission.")
        print("=" * 70)
        return True
    else:
        print("[ERROR] One or more quality assurance checks failed.")
        print("Resolve the errors detailed above before submitting a pull request.")
        print("=" * 70)
        return False


def main():
    success = run_all_quality_checks()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
