"""Protect the published study files and verify their SHA-256 checksums."""
import hashlib
from pathlib import Path

from design import SNAPSHOT, STUDIES


def is_snapshot(root):
    return Path(root).resolve() == SNAPSHOT.resolve()


def require_writable(path):
    if Path(path).resolve().is_relative_to(SNAPSHOT.resolve()):
        raise ValueError("The distributed results are read-only. Choose another output directory.")


def verify_snapshot(folder):
    """Check all published files for one study, even without the graph inputs."""
    names = ("measurements.csv", "allocations.csv.gz", "summary.csv")
    expected = {f"{study}/{name}" for study in STUDIES for name in names}
    expected.add("table_ii/table_ii.csv")
    entries = {}
    with (folder.parent / "checksums.sha256").open(encoding="ascii") as stream:
        for line in stream:
            digest, filename = line.strip().split("  ", 1)
            if filename in entries:
                raise ValueError(f"Duplicate checksum for {filename}")
            entries[filename] = digest
    if entries.keys() != expected or folder.name not in STUDIES:
        raise ValueError("Checksum manifest does not match the published study files")
    for filename, digest in entries.items():
        if not filename.startswith(folder.name + "/"):
            continue
        path = folder.parent / filename
        content = path.read_bytes()
        if path.suffix == ".csv":
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Distributed results have changed in {path}")
