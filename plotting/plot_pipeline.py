"""Shared chart routines for budget and sensitivity panels."""
from io import BytesIO
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
# Embed TrueType subsets in both the individual panels and the assembled figures.
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
from pypdf import PdfReader, PdfWriter, Transformation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from aggregate import aggregate
from design import PERCENT as EXPECTED_BUDGETS, OUTPUT, config
from snapshot import is_snapshot, require_writable

STYLES = (("#1f77b4", "o"), ("#d62728", "D"), ("#2ca02c", "s"),
          ("#9467bd", "^"), ("#ff7f0e", "P"), ("#8c564b", "v"))
METRICS = {"profit": (r"Net profit $h(\mathbf{x})$", False),
           "Q_eval": (r"Calls to $f$", True),
           "solve_seconds": ("Solve time (s)", True)}
META = {"CreationDate": None, "ModDate": None}

def read(root, study):
    """Validate the complete study and summary before opening any figure files."""
    rows = aggregate(study, root, verify=True)
    return [{k: str(v) for k, v in row.items()} for row in rows]

def figure_directory(root, out):
    if out is None:
        out = OUTPUT / "published-figures" if is_snapshot(root) else root / "figures"
    require_writable(out)
    return out

def compact_number(value: float, _position: int | None = None) -> str:
    for scale, suffix in ((1.0e9, "B"), (1.0e6, "M"), (1.0e3, "K")):
        if abs(value) >= scale:
            return f"{value / scale:.1f}".rstrip("0").rstrip(".") + suffix
    if abs(value) >= 100.0:
        return f"{value:.0f}"
    if abs(value) >= 1.0:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if value == 0.0:
        return "0"
    if abs(value) >= 0.01:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.1e}"

def finish_axis(axis, ylabel: str, log_scale: bool, floor_zero: bool,
                label_y: float = 0.5) -> None:
    axis.set_xlabel(r"Budget $B$", fontsize=36.0, labelpad=7)
    axis.set_ylabel(ylabel, fontsize=25.0, labelpad=9, y=label_y)
    axis.set_xticks(EXPECTED_BUDGETS)
    axis.set_xticklabels([str(value) for value in EXPECTED_BUDGETS])
    axis.tick_params(axis="both", labelsize=28.0, pad=4)
    axis.grid(True, which="major", alpha=0.28)
    if log_scale:
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=7))
        axis.yaxis.set_major_formatter(FuncFormatter(compact_number))
        axis.yaxis.set_minor_locator(NullLocator())
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
        axis.yaxis.set_major_formatter(FuncFormatter(compact_number))
    axis.margins(x=0.04, y=0.10)
    if floor_zero and not log_scale:
        axis.set_ylim(bottom=0)

def plot_intervals(axis, budgets, intervals, log_scale, label, color, marker):
    means = [entry[0] for entry in intervals]
    lowers = [entry[1] for entry in intervals]
    uppers = [entry[2] for entry in intervals]
    if log_scale:
        lowers = [max(1.0e-12, value) for value in lowers]
        uppers = [max(1.0e-12, value) for value in uppers]
    axis.plot(budgets, means, color=color, marker=marker,
              markerfacecolor="none", markeredgewidth=1.5,
              markersize=20.0, linewidth=1.6, label=label)
    axis.fill_between(budgets, lowers, uppers, color=color, alpha=0.10)

def legend_figure(styles, *, columns=None, **spacing) -> plt.Figure:
    figure = plt.figure(figsize=(8.0, 1.08))
    handles = [
        Line2D([0], [0], color=color, marker=marker, markerfacecolor="none",
               markeredgewidth=1.5, markersize=21.0, linewidth=1.6, label=label)
        for _, label, color, marker in styles
    ]
    options = {"handlelength": 2.1, "columnspacing": 2.0, **spacing}
    figure.legend(handles=handles, loc="center", ncol=columns or len(handles),
                  frameon=False, fontsize=32.0, **options)
    return figure

def adapt_ticks(ax):
    # Keep enough precision for subsecond time labels.
    lo, hi = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    if len(ticks) < 2:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    fmt = ax.yaxis.get_major_formatter()
    def precise(x, i):
        label = fmt(x, i)
        scale = {"K": 1e3, "M": 1e6, "B": 1e9}.get(label[-1:], 1)
        value = float(label[:-1] if scale > 1 else label) * scale
        if math.isclose(value, x, abs_tol=1e-12):
            return label
        return f"{x / scale:g}" + (label[-1] if scale > 1 else "")

    if any(precise(x, i) != fmt(x, i) for i, x in enumerate(ticks)):
        ax.yaxis.set_major_formatter(FuncFormatter(precise))
        ax.figure.tight_layout(rect=(0.25, 0.18, 0.99, 0.98))

def panels(path, rows, styles, metrics, axis=None, dashed=False):
    """Write the legend and only the metric pages used in the manuscript."""
    by = {}
    for r in rows:
        key = (r["parameter" if axis else "method"], float(r["percent"]))
        if key in by:
            raise ValueError(f"Duplicate curve point {key}")
        by[key] = r
    if set(by) != {(name, b) for name, *_ in styles for b in EXPECTED_BUDGETS}:
        raise ValueError(f"Incomplete or unexpected curves for {path.name}")
    kwargs = {} if not axis else dict(columns=(len(styles) + 1) // 2, handlelength=1.4,
                                      handletextpad=0.35, columnspacing=0.65, labelspacing=0.25)
    path.parent.mkdir(exist_ok=True, parents=True)
    with PdfPages(path, metadata=META) as pdf:
        legend = legend_figure(styles, **kwargs)
        if dashed:
            legend.legends[0].get_lines()[-1].set_linestyle("--")
        pdf.savefig(legend, bbox_inches="tight", transparent=True)
        plt.close(legend)
        for metric in metrics:
            ylabel, log = METRICS[metric]
            figure, ax = plt.subplots(figsize=(13, 8))
            for name, label, color, marker in styles:
                points = [[float(by[name, b][metric+s]) for s in ("", "_lo", "_hi")]
                          for b in EXPECTED_BUDGETS]
                if any(not all(map(math.isfinite, p)) or not p[1] <= p[0] <= p[2]
                       or (log and p[0] <= 0) for p in points):
                    raise ValueError(f"Invalid data in {path.name} for {metric}")
                plot_intervals(ax, EXPECTED_BUDGETS, points, log, label, color, marker)
            finish_axis(ax, ylabel, log, False)
            ax.set_xscale("log")
            ax.xaxis.label.set_text("Budget (%)")
            ticks = (0.1, 0.3, 1, 5, 20, 100)
            ax.set_xticks(ticks, [str(t) for t in ticks])
            if log:
                low, high = ax.get_ylim()
                if high / low < 10:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            figure.tight_layout(rect=(0.25, 0.18, 0.99, 0.98))
            if dashed:
                ax.lines[-1].set_linestyle("--")
            if axis:
                adapt_ticks(ax)
            pdf.savefig(figure, bbox_inches="tight", transparent=True)
            plt.close(figure)

def assemble(folder, number, datasets, names, *, column_legends=False):
    """Use a shared legend for budget rows or one legend per sensitivity column."""
    width, height = 540, 308 if column_legends else 327
    centers = [94, 270, 446]
    labels = plt.figure(figsize=(width/72, height/72))

    def label(x, y, text):
        labels.text(x/width, y/height, text, fontsize=8, family="serif",
                    ha="center", va="center")

    layers = []

    def place(page, x, top, max_width, max_height):
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        scale = min(max_width/w, max_height/h)
        transform = Transformation().scale(scale).translate(x - w*scale/2, top - h*scale)
        layers.append((page, transform))

    if column_legends:
        label(270, height - 9, datasets[0])
        for j, path in enumerate(names[0]):
            pdf = PdfReader(folder / path)
            place(pdf.pages[0], centers[j], height - 17, 170, 27)
            for i in range(2):
                top = height - 48 - 131*i
                place(pdf.pages[i+1], centers[j], top, 169, 112)
                label(centers[j], top - 118, f"({chr(97+3*i+j)})")
    else:
        legend = PdfReader(folder / names[0][0]).pages[0]
        place(legend, 270, height - 3, 270 if number == 1 else 244, 23)
        for i, (dataset, paths) in enumerate(zip(datasets, names)):
            top = height - (35 + 145*i)
            label(270, top, dataset)
            for j, path in enumerate(paths):
                pdf = PdfReader(folder / path)
                place(pdf.pages[j+1], centers[j], top - 10, 169, 112)
                label(centers[j], top - 128, f"({chr(97+3*i+j)})")
    buf = BytesIO()
    labels.savefig(buf, format="pdf", metadata=META)
    plt.close(labels)
    page = PdfReader(buf).pages[0]
    for layer, transform in layers:
        page.merge_transformed_page(layer, transform)
    writer = PdfWriter()
    writer.add_page(page)
    writer.write(folder / f"figure_{number}.pdf")
