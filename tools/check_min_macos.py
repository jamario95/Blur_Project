"""Fail if any Mach-O binary under the given paths needs a newer macOS than config.MIN_MACOS.

Usage: python tools/check_min_macos.py <path> [<path>...]
Needs `otool` (Xcode Command Line Tools). Exit code 1 lists the offending files.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MIN_MACOS  # noqa: E402

MACHO_MAGIC = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xfe\xed\xfa\xcf"}


def version_tuple(v):
    return tuple(int(p) for p in v.split("."))


def min_os(path):
    """Highest 'minos' (LC_BUILD_VERSION) or 'version' (LC_VERSION_MIN_MACOSX) in the file, or None."""
    out = subprocess.run(["otool", "-l", str(path)], capture_output=True, text=True).stdout
    found, cmd = [], None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("cmd "):
            cmd = line.split()[1]
        elif cmd == "LC_BUILD_VERSION" and line.startswith("minos "):
            found.append(line.split()[1])
        elif cmd == "LC_VERSION_MIN_MACOSX" and line.startswith("version "):
            found.append(line.split()[1])
    return max(found, key=version_tuple) if found else None


def macho_files(paths):
    for root in paths:
        root = Path(root)
        for p in ([root] if root.is_file() else root.rglob("*")):
            if p.is_file() and not p.is_symlink():
                with open(p, "rb") as f:
                    if f.read(4) in MACHO_MAGIC:
                        yield p


def too_new(paths):
    limit = version_tuple(MIN_MACOS)
    bad = []
    for p in macho_files(paths):
        v = min_os(p)
        if v and version_tuple(v) > limit:
            bad.append((str(p), v))
    return bad


if __name__ == "__main__":
    bad = too_new(sys.argv[1:])
    for path, v in bad:
        print(f"needs macOS {v} (limit {MIN_MACOS}): {path}")
    print(f"checked against macOS {MIN_MACOS}: {'OK' if not bad else f'{len(bad)} file(s) too new'}")
    sys.exit(1 if bad else 0)
