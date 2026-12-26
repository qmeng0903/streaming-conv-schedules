"""Reproduce the reported statistics offline with Python 3.10+."""
import difflib
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CASES = [
    ("check_plans.py", "expected/plan_expected.txt"),
    ("analyze.py", "expected/expected.txt"),
    ("paper_results.py", "expected/paper_expected.txt"),
    ("latency_sensitivity.py", "expected/latency_expected.txt"),
    ("validation.py", "expected/validation_expected.txt"),
    ("plot_reversals.py", "docs/reversals.svg"),
]


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="ascii")
    checked = set()
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if (not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", name)
                or ".." in path.parts or path.as_posix() != name or name in checked):
            raise ValueError(f"Invalid manifest entry {name!r}")
        file = ROOT / path
        if file.resolve() != file or not file.is_file():
            raise ValueError(f"Missing or linked file: {name}")
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}. Check the file contents and LF endings.")
        checked.add(name)
    if not all(("analysis/" + file) in checked and ref in checked for file, ref in CASES):
        raise ValueError("Incomplete manifest")
    config = json.loads((ROOT / "data/settings.json").read_text(encoding="utf-8"))
    for name in ("fused.py", "mask.py", "mech.py"):
        if hashlib.sha256((ROOT / "kernels" / name).read_bytes()).hexdigest() != config["kernel_sha256"][name]:
            raise ValueError(f"Kernel digest mismatch: {name}")
    print(f"Verified {len(checked)} files and the three recorded Triton kernel digests.")


def verify_results():
    for file, ref in CASES:
        result = subprocess.check_output(
            [sys.executable, "-B", "-E", "-X", "utf8", "analysis/" + file],
            cwd=ROOT, text=True, encoding="utf-8")
        expected = (ROOT / ref).read_text(encoding="utf-8")
        if result.strip().splitlines() != expected.strip().splitlines():
            delta = difflib.unified_diff(expected.splitlines(), result.splitlines(), ref, file, lineterm="")
            print("\n".join(delta))
            raise SystemExit(f"Output mismatch in {file}")
        print(f"{file} matches {ref}.")


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or later.")
    verify_files()
    verify_results()
    print("All archived-data checks passed.")
