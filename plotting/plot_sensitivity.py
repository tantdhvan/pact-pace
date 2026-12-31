"""Recreate Figures 3 and 4 from the one-factor sensitivity summaries."""
import argparse
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from plot_pipeline import OUTPUT, STYLES, assemble, config, figure_directory, panels, read

SYMBOLS = {"epsilon": r"\varepsilon", "price": r"\rho_c", "capacity": "u"}
STUDIES = ((3, "FilmTrust"), (4, "Facebook"))
METRICS = ("profit", "Q_eval")


def manuscript_pages(folder, dataset, paths):
    """Pack the three legends, profit panels and query panels in reading order."""
    columns = [PdfReader(folder / path) for path in paths]
    writer = PdfWriter()
    for index in range(1 + len(METRICS)):
        for pdf in columns:
            writer.add_page(pdf.pages[index])
    writer.write(folder / f"{dataset}_sensitivity.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = figure_directory(args.root, args.out)
    data = read(args.root, "sensitivity")
    spec = config("sensitivity")
    for number, ds in STUDIES:
        folder = out / f"figure_{number}"
        title = f"{ds} ({spec[ds]['method']})"
        paths = []
        for axis in SYMBOLS:
            levels = sorted({v for settings in spec.values() for v in settings[axis]})
            dashed = ds == "Facebook" and axis == "price"
            styles = []
            for value in spec[ds][axis]:
                star = "^{*}" if dashed and value == 0.6 else ""
                label = f"${SYMBOLS[axis]}={value}{star}$"
                styles.append((str(value), label, *STYLES[levels.index(value)]))
            subset = [r for r in data if r["dataset"] == ds and r["axis"] == axis]
            paths.append(f"{ds}_{axis}.pdf")
            panels(folder / paths[-1], subset, styles, METRICS, axis, dashed)
        manuscript_pages(folder, ds, paths)
        assemble(folder, number, [title], [paths], column_legends=True)
        print(f"Figure {number} written to {folder}")


if __name__ == "__main__":
    main()
