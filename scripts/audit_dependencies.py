"""
Environment Reproducibility & Dependency Audit Utility.

Parses requirements.txt, checks installed Python package versions across core
data, ML, visualization, and FastAPI/Uvicorn stacks using importlib.metadata,
generates deterministic pinned freeze lines, and exports structured JSON and
Markdown audit reports (zero emojis).

Assigned for Week 10 Task 10.11 (Issue #253) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_REQUIREMENTS_PATH = PROJECT_ROOT / "requirements.txt"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "outputs" / "dependency_audit.json"
DEFAULT_OUTPUT_MD = PROJECT_ROOT / "outputs" / "dependency_audit_report.md"

_CATEGORY_MAP: Dict[str, str] = {
    "pandas": "data",
    "numpy": "data",
    "scipy": "data",
    "scikit-learn": "ml",
    "xgboost": "ml",
    "lightgbm": "ml",
    "joblib": "ml",
    "shap": "ml",
    "matplotlib": "visualization",
    "seaborn": "visualization",
    "reportlab": "visualization",
    "pillow": "visualization",
    "fastapi": "web_api",
    "uvicorn": "web_api",
    "jinja2": "web_api",
    "pydantic": "web_api",
    "httpx": "web_api",
    "opentelemetry-api": "web_api",
    "starlette": "web_api",
}

# Supplementary packages commonly used in CI, plotting, and API testing
SUPPLEMENTARY_PACKAGES: Tuple[str, ...] = (
    "matplotlib",
    "reportlab",
    "httpx",
)

_REQ_LINE_PATTERN = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*(.*?)\s*$"
)
_CLAUSE_PATTERN = re.compile(r"^\s*(===|==|~=|!=|>=|<=|>|<)\s*([A-Za-z0-9._+-]+)\s*$")
_VERSION_PATTERN = re.compile(
    r"^v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)"
    r"(?:(?P<pre_l>a|b|rc|alpha|beta|pre|preview)(?P<pre_n>\d*))?"
    r"(?:\.post(?P<post>\d+))?"
    r"(?:\.dev(?P<dev>\d+))?"
    r"(?:\+[A-Za-z0-9._-]+)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedRequirement:
    """Parsed requirement line extracted from requirements.txt."""

    name: str
    canonical_name: str
    specifier: str
    raw_line: str
    category: str


@dataclass(frozen=True)
class PackageAuditEntry:
    """Audit result for a single required or supplementary dependency."""

    name: str
    canonical_name: str
    category: str
    required: bool
    specifier: str
    installed_version: Optional[str]
    status: str  # "PASS", "VERSION_MISMATCH", "MISSING"
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry into a plain dictionary."""
        return asdict(self)


def canonicalize_package_name(name: str) -> str:
    """Normalize package name according to PEP 503 rules."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Package name must be a non-empty string.")
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def classify_package(name: str) -> str:
    """Map package name to its system domain category."""
    return _CATEGORY_MAP.get(canonicalize_package_name(name), "other")


def _parse_version_key(version_str: str) -> Tuple[int, Tuple[int, ...], int, int, int, int]:
    """Parse a version string into a sortable PEP 440-inspired comparison tuple."""
    match = _VERSION_PATTERN.match(version_str.strip())
    if not match:
        raise ValueError(f"Unsupported version format: '{version_str}'")

    epoch = int(match.group("epoch") or 0)
    release_parts = tuple(int(p) for p in match.group("release").split("."))
    # Pad trailing zeros consistently for comparison without altering semantics
    pre_label = (match.group("pre_l") or "").lower()
    pre_num = int(match.group("pre_n") or 0)
    post_num = match.group("post")
    dev_num = match.group("dev")

    if dev_num is not None:
        phase = -2
        phase_num = int(dev_num)
    elif pre_label:
        pre_map = {"a": 1, "alpha": 1, "b": 2, "beta": 2, "rc": 3, "pre": 3, "preview": 3}
        phase = -1
        phase_num = pre_map[pre_label] * 10000 + pre_num
    elif post_num is not None:
        phase = 1
        phase_num = int(post_num)
    else:
        phase = 0
        phase_num = 0

    return (epoch, release_parts, phase, phase_num, 0, 0)


def _compare_versions(lhs: str, rhs: str) -> int:
    """Compare two version strings (-1 if lhs < rhs, 0 if equal, 1 if lhs > rhs)."""
    l_epoch, l_rel, l_phase, l_pnum, _, _ = _parse_version_key(lhs)
    r_epoch, r_rel, r_phase, r_pnum, _, _ = _parse_version_key(rhs)

    if l_epoch != r_epoch:
        return -1 if l_epoch < r_epoch else 1

    max_len = max(len(l_rel), len(r_rel))
    l_pad = l_rel + (0,) * (max_len - len(l_rel))
    r_pad = r_rel + (0,) * (max_len - len(r_rel))
    if l_pad != r_pad:
        return -1 if l_pad < r_pad else 1

    if l_phase != r_phase:
        return -1 if l_phase < r_phase else 1
    if l_pnum != r_pnum:
        return -1 if l_pnum < r_pnum else 1
    return 0


def version_satisfies_specifier(installed_version: str, specifier: str) -> Tuple[bool, str]:
    """
    Evaluate whether installed_version satisfies a comma-separated requirement
    specifier (supports ==, ===, !=, >=, <=, >, <, ~=).
    """
    cleaned = specifier.strip()
    if not cleaned:
        return True, "No version pin specified."

    for clause in cleaned.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = _CLAUSE_PATTERN.match(clause)
        if not match:
            return False, f"Unrecognized specifier clause '{clause}'."

        op, target = match.group(1), match.group(2)
        if op == "===":
            if installed_version.strip() != target.strip():
                return False, f"Installed {installed_version} does not match '{clause}'."
            continue

        try:
            cmp_val = _compare_versions(installed_version, target)
        except ValueError as exc:
            return False, str(exc)

        if op == "==" and cmp_val != 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == "!=" and cmp_val == 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == ">=" and cmp_val < 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == "<=" and cmp_val > 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == ">" and cmp_val <= 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == "<" and cmp_val >= 0:
            return False, f"Installed {installed_version} violates '{clause}'."
        if op == "~=":
            if cmp_val < 0:
                return False, f"Installed {installed_version} violates '{clause}'."
            target_parts = _parse_version_key(target)[1]
            if len(target_parts) >= 2:
                upper_prefix = list(target_parts[:-1])
                upper_prefix[-1] += 1
                upper_bound = ".".join(str(x) for x in upper_prefix)
                if _compare_versions(installed_version, upper_bound) >= 0:
                    return False, f"Installed {installed_version} violates '{clause}' (< {upper_bound})."

    return True, "Satisfies required version specifier."


def parse_requirements_lines(lines: Sequence[str]) -> List[ParsedRequirement]:
    """Parse non-empty requirement lines, stripping comments, extras, and markers."""
    parsed: List[ParsedRequirement] = []
    for raw in lines:
        no_comment = raw.split("#", 1)[0].strip()
        if not no_comment or no_comment.startswith("-"):
            continue
        # Strip optional PEP 508 environment marker suffix (e.g., '; python_version >= "3.10"')
        req_body = no_comment.split(";", 1)[0].strip()
        if not req_body:
            continue
        match = _REQ_LINE_PATTERN.match(req_body)
        if not match:
            raise ValueError(f"Unable to parse requirement line: '{raw.strip()}'")
        pkg_name = match.group(1)
        specifier = match.group(2).strip()
        canonical = canonicalize_package_name(pkg_name)
        parsed.append(
            ParsedRequirement(
                name=pkg_name,
                canonical_name=canonical,
                specifier=specifier,
                raw_line=raw.strip(),
                category=classify_package(canonical),
            )
        )
    return parsed


def parse_requirements_file(requirements_path: Union[str, Path]) -> List[ParsedRequirement]:
    """Read and parse a requirements.txt file cleanly."""
    path = Path(requirements_path)
    if not path.is_file():
        raise FileNotFoundError(f"Requirements file not found: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    return parse_requirements_lines(lines)


def _lookup_installed_version(package_name: str) -> Optional[str]:
    """Return installed version using importlib.metadata or None when absent."""
    for candidate in (package_name, canonicalize_package_name(package_name)):
        try:
            return importlib.metadata.version(candidate)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _audit_single_package(
    name: str,
    canonical_name: str,
    specifier: str,
    category: str,
    required: bool,
) -> PackageAuditEntry:
    """Audit one package against importlib.metadata and optional version bounds."""
    installed = _lookup_installed_version(name)
    if installed is None:
        return PackageAuditEntry(
            name=name,
            canonical_name=canonical_name,
            category=category,
            required=required,
            specifier=specifier,
            installed_version=None,
            status="MISSING",
            notes="Package is not installed in the active Python environment.",
        )

    ok, msg = version_satisfies_specifier(installed, specifier)
    return PackageAuditEntry(
        name=name,
        canonical_name=canonical_name,
        category=category,
        required=required,
        specifier=specifier,
        installed_version=installed,
        status="PASS" if ok else "VERSION_MISMATCH",
        notes=msg,
    )


def audit_environment(
    requirements_path: Union[str, Path] = DEFAULT_REQUIREMENTS_PATH,
    supplementary_packages: Sequence[str] = SUPPLEMENTARY_PACKAGES,
) -> Dict[str, Any]:
    """
    Audit installed Python packages against requirements.txt and supplementary
    visualization/testing libraries, returning a structured JSON-ready report.
    """
    req_path = Path(requirements_path)
    if not req_path.is_absolute():
        req_path = PROJECT_ROOT / req_path
    requirements = parse_requirements_file(req_path)

    required_entries: List[PackageAuditEntry] = []
    seen_canonical = set()
    for req in requirements:
        seen_canonical.add(req.canonical_name)
        required_entries.append(
            _audit_single_package(
                name=req.name,
                canonical_name=req.canonical_name,
                specifier=req.specifier,
                category=req.category,
                required=True,
            )
        )

    supplementary_entries: List[PackageAuditEntry] = []
    for pkg in supplementary_packages:
        canonical = canonicalize_package_name(pkg)
        if canonical in seen_canonical:
            continue
        supplementary_entries.append(
            _audit_single_package(
                name=pkg,
                canonical_name=canonical,
                specifier="",
                category=classify_package(canonical),
                required=False,
            )
        )

    all_entries = required_entries + supplementary_entries
    freeze_lines = sorted(
        f"{entry.canonical_name}=={entry.installed_version}"
        for entry in all_entries
        if entry.installed_version is not None
    )

    passed_count = sum(1 for e in required_entries if e.status == "PASS")
    mismatch_count = sum(1 for e in required_entries if e.status == "VERSION_MISMATCH")
    missing_count = sum(1 for e in required_entries if e.status == "MISSING")
    supp_installed = sum(1 for e in supplementary_entries if e.installed_version is not None)

    try:
        rel_req = req_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_req = req_path.as_posix()

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "requirements_path": rel_req,
        "environment": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "summary": {
            "total_required": len(required_entries),
            "installed_count": len(required_entries) - missing_count,
            "passed_count": passed_count,
            "mismatch_count": mismatch_count,
            "missing_count": missing_count,
            "supplementary_checked": len(supplementary_entries),
            "supplementary_installed": supp_installed,
            "all_required_satisfied": (mismatch_count == 0 and missing_count == 0),
        },
        "packages": [entry.to_dict() for entry in required_entries],
        "supplementary_packages": [entry.to_dict() for entry in supplementary_entries],
        "freeze_lines": freeze_lines,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a structured, zero-emoji Markdown dependency audit report."""
    env = report["environment"]
    summary = report["summary"]
    overall = "PASS" if summary["all_required_satisfied"] else "FAIL"

    lines = [
        "# Python Environment & Dependency Audit Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Requirements File**: `{report['requirements_path']}`",
        f"- **Python Version**: `{env['python_version']}` ({env['python_implementation']})",
        f"- **Platform**: `{env['platform']}`",
        f"- **Overall Status**: **{overall}**",
        "",
        "## Audit Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Required Packages Checked | {summary['total_required']} |",
        f"| Required Installed | {summary['installed_count']} |",
        f"| Required Passed | {summary['passed_count']} |",
        f"| Version Mismatches | {summary['mismatch_count']} |",
        f"| Missing Required | {summary['missing_count']} |",
        f"| Supplementary Installed | {summary['supplementary_installed']} / {summary['supplementary_checked']} |",
        "",
        "## Required Dependencies (`requirements.txt`)",
        "",
        "| Package | Category | Specifier | Installed | Status |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for pkg in report["packages"]:
        spec_txt = pkg["specifier"] if pkg["specifier"] else "(any)"
        inst_txt = pkg["installed_version"] if pkg["installed_version"] else "(missing)"
        lines.append(
            f"| `{pkg['name']}` | `{pkg['category']}` | `{spec_txt}` | `{inst_txt}` | **{pkg['status']}** |"
        )

    if report["supplementary_packages"]:
        lines.extend([
            "",
            "## Supplementary Visualization & Testing Dependencies",
            "",
            "| Package | Category | Installed | Status |",
            "| :--- | :--- | :--- | :---: |",
        ])
        for pkg in report["supplementary_packages"]:
            inst_txt = pkg["installed_version"] if pkg["installed_version"] else "(missing)"
            lines.append(
                f"| `{pkg['name']}` | `{pkg['category']}` | `{inst_txt}` | **{pkg['status']}** |"
            )

    lines.extend([
        "",
        "## Pinned Environment Freeze",
        "",
        "```text",
        *report["freeze_lines"],
        "```",
        "",
    ])
    return "\n".join(lines)


def _resolve_target(path: Union[str, Path]) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def export_audit_reports(
    report: Dict[str, Any],
    output_json: Optional[Union[str, Path]] = DEFAULT_OUTPUT_JSON,
    output_md: Optional[Union[str, Path]] = DEFAULT_OUTPUT_MD,
    freeze_output: Optional[Union[str, Path]] = None,
) -> Dict[str, Optional[Path]]:
    """Persist structured JSON, Markdown, and optional freeze text artifacts."""
    json_path: Optional[Path] = None
    md_path: Optional[Path] = None
    freeze_path: Optional[Path] = None

    if output_json is not None:
        json_path = _resolve_target(output_json)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if output_md is not None:
        md_path = _resolve_target(output_md)
        md_path.write_text(render_markdown_report(report), encoding="utf-8")

    if freeze_output is not None:
        freeze_path = _resolve_target(freeze_output)
        freeze_path.write_text("\n".join(report["freeze_lines"]) + "\n", encoding="utf-8")

    return {"json_path": json_path, "md_path": md_path, "freeze_path": freeze_path}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI options for dependency auditing and report export."""
    parser = argparse.ArgumentParser(
        description="Audit installed Python packages against requirements.txt and export reports."
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=DEFAULT_REQUIREMENTS_PATH,
        help="Path to requirements.txt.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Destination path for structured JSON audit report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_OUTPUT_MD,
        help="Destination path for Markdown audit summary.",
    )
    parser.add_argument(
        "--freeze-output",
        type=Path,
        default=None,
        help="Optional path to write sorted pinned freeze lines.",
    )
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Exit with code 1 if any required dependency is missing or mismatched.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress console summary.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = audit_environment(requirements_path=args.requirements)
    export_audit_reports(
        report=report,
        output_json=args.output_json,
        output_md=args.output_md,
        freeze_output=args.freeze_output,
    )

    if not args.quiet:
        s = report["summary"]
        status = "PASS" if s["all_required_satisfied"] else "FAIL"
        print("=" * 70)
        print("MIMIC-IV VENTILATOR SYSTEM - DEPENDENCY & ENVIRONMENT AUDIT")
        print("=" * 70)
        print(f"Python              : {report['environment']['python_version']}")
        print(f"Required Packages   : {s['passed_count']}/{s['total_required']} PASS")
        print(f"Version Mismatches  : {s['mismatch_count']}")
        print(f"Missing Required    : {s['missing_count']}")
        print(f"Supplementary Found : {s['supplementary_installed']}/{s['supplementary_checked']}")
        print(f"Overall Status      : {status}")
        print("=" * 70)

    if args.fail_on_missing and not report["summary"]["all_required_satisfied"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
