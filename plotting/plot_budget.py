"""Recreate Figures 1 and 2 from the budget summary."""
import argparse
from pathlib import Path
from plot_pipeline import OUTPUT, STYLES, METRICS, assemble, figure_directory, panels, read

STUDIES = [(("FilmTrust", "NIPS"), ("DG", "PACE", "CSG")),
           (("Facebook", "AstroPh"), ("USG", "PACT", "LYG"))]
LABELS = {"LYG": "Lu-Yang-Gao"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = figure_directory(args.root, args.out)
    data = read(args.root, "budget")
    for number, (datasets, methods) in enumerate(STUDIES, 1):
        folder = out / f"figure_{number}"
        styles = [(m, LABELS.get(m, m), *s) for m, s in zip(methods, STYLES)]
        for ds in datasets:
            subset = [r for r in data if r["dataset"] == ds]
            panels(folder / f"{ds}.pdf", subset, styles, METRICS)
        assemble(folder, number, datasets, [[f"{ds}.pdf"] * 3 for ds in datasets])
        print(f"Figure {number} written to {folder}")


if __name__ == "__main__":
    main()
