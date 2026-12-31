"""Verify downloads and extract only the input files used by the graph loaders."""
import argparse
import gzip
import tarfile
from pathlib import Path
from sources import KONECT, ROOT, INPUTS, SOURCES, checked, verify_input


def nips_edges(raw):
    """Relabel used words in order of first appearance, matching the KONECT edge list."""
    lines = gzip.decompress(raw).splitlines()
    if lines[:3] != [b"1500", b"12419", b"746316"]:
        raise ValueError("Unexpected UCI document matrix dimensions")
    words = {}
    out = bytearray(b"% bip positive\n")
    for line in lines[3:]:
        doc, word, count = line.split()
        if word not in words:
            words[word] = str(len(words) + 1).encode("ascii")
        out.extend(b"\t".join((doc, words[word], count)) + b"\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", action="append", choices=SOURCES)
    p.add_argument("--data-root", type=Path, default=ROOT)
    args = p.parse_args()
    root = args.data_root
    (root / "processed").mkdir(exist_ok=True, parents=True)
    for name in args.dataset or SOURCES:
        filename, _, digest = SOURCES[name]
        if name == "NIPS" and (root / "raw" / KONECT[0]).is_file():
            filename, digest = KONECT
        source = root / "raw" / filename
        raw = checked(name, source.read_bytes(), digest)
        if name in INPUTS:
            filename, digest = INPUTS[name]
            if name == "NIPS" and source.name == KONECT[0]:
                with tarfile.open(source, "r:bz2") as archive:
                    payload = archive.extractfile("bag-nips/out.bag-nips").read()
            elif name == "NIPS":
                payload = nips_edges(raw)
            else:
                payload = gzip.decompress(raw)
            target = root / "processed" / filename
            target.write_bytes(checked(name, payload, digest))
        verify_input(root, name)
        print(f"{name} ready")


if __name__ == "__main__":
    main()
