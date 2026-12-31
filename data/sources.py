import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KONECT = ("bag-nips.tar.bz2", "5fc06b3f59ff033db1cb431f7b4b2130a78eb0c9f55f86559eff8bcf2e250af6")
SOURCES = {
    "FilmTrust": ("filmtrust-ratings.txt",
                  "https://raw.githubusercontent.com/guoguibing/librec/master/librec/demo/Datasets/FilmTrust/ratings.txt",
                  "241167424e24d588e8871d68641e94ead98d5b3a4f0db01ef3181a74ad35e7a1"),
    "NIPS": ("docword.nips.txt.gz",
             "https://archive.ics.uci.edu/ml/machine-learning-databases/bag-of-words/docword.nips.txt.gz",
             "d45f9f7ceeadf118117e14346f018273007b765593a4dbe02915d37a1faa58b7"),
    "Facebook": ("facebook_combined.txt.gz", "https://snap.stanford.edu/data/facebook_combined.txt.gz",
                 "125e84db872eeba443d270c70315c256b0af43a502fcfe51f50621166ad035d7"),
    "AstroPh": ("ca-AstroPh.txt.gz", "https://snap.stanford.edu/data/ca-AstroPh.txt.gz",
                "51bf1e2cace269b884481a8502474efa67c0fd01d998ff7f5a154d7d3e527f27"),
}
INPUTS = {
    "NIPS": ("out.bag-nips", "6b30d549b61ba42aca3acde640077ac6e68b3889c8ee5d9921c9c2876fda54c1"),
    "Facebook": ("facebook_combined.txt", "f41c026ed8af3cc3359f1ca5573d0605fb09ae0eefa34544b820fd8c6e2ef296"),
    "AstroPh": ("ca-AstroPh.txt", "bd3e40ba69bfccc0b3d8a0b14f877ae6d034b841b7b782955963df0b402d5db7"),
}


def checked(name, data, digest):
    if name == "FilmTrust":
        data = data.replace(b"\r\n", b"\n")
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{name} checksum mismatch ({actual}). See data/README.md.")
    return data


def input_bytes(root, name):
    if name == "FilmTrust":
        filename, _, digest = SOURCES[name]
        path = root / "raw" / filename
    else:
        filename, digest = INPUTS[name]
        path = root / "processed" / filename
    return checked(name, path.read_bytes(), digest)


def verify_input(root, name):
    """Verify the solver input and return its content identity."""
    return hashlib.sha256(input_bytes(root, name)).hexdigest()
