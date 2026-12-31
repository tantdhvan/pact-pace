"""Fetch the four graph inputs or import a local copy with the same SHA-256."""
import argparse
from pathlib import Path
from urllib.request import urlopen
from sources import KONECT, ROOT, SOURCES, checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", action="append", choices=SOURCES)
    p.add_argument("--from-dir", type=Path, help="Local directory containing the original downloads")
    p.add_argument("--data-root", type=Path, default=ROOT)
    args = p.parse_args()
    raw = args.data_root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in args.dataset or SOURCES:
        filename, url, digest = SOURCES[name]
        if name == "NIPS" and ((raw / KONECT[0]).exists() or
                               (args.from_dir and (args.from_dir / KONECT[0]).is_file())):
            filename, digest = KONECT
        target = raw / filename
        try:
            if target.exists():
                checked(name, target.read_bytes(), digest)
            else:
                if args.from_dir:
                    payload = (args.from_dir / filename).read_bytes()
                else:
                    with urlopen(url, timeout=45) as response:
                        payload = response.read(16 * 1024 * 1024)
                target.write_bytes(checked(name, payload, digest))
            print(f"{name} verified")
        except (OSError, ValueError) as exc:
            failures.append(f"{name} ({url}) {exc}")
    if failures:
        raise SystemExit("\n".join(failures) + "\nSee data/README.md for offline import.")


if __name__ == "__main__":
    main()
