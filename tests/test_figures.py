"""Check the four published figures against the plotting commands and panel PDFs."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]


def text(page):
    """Ignore differences in spacing between PDF text extractors."""
    return "".join(page.extract_text().split())


class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.out = Path(work.name)
        for script in ("plot_budget.py", "plot_sensitivity.py"):
            subprocess.run([sys.executable, str(ROOT / "plotting" / script),
                            "--root", str(ROOT / "results"), "--out", str(cls.out)],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

    def test_assembled_figures(self):
        titles = {1: ("FilmTrust", "NIPS"), 2: ("Facebook", "AstroPh"),
                  3: ("FilmTrust(PACE)",), 4: ("Facebook(PACT)",)}
        expected = {f"figure_{i}.pdf" for i in titles}
        self.assertEqual({p.name for p in (ROOT / "figures").glob("*.pdf")}, expected)
        self.assertEqual({p.name for p in self.out.glob("*/figure_*.pdf")}, expected)
        for number, datasets in titles.items():
            name = f"figure_{number}"
            for folder in (self.out / name, ROOT / "figures"):
                with self.subTest(figure=number, folder=folder):
                    pages = PdfReader(folder / f"{name}.pdf").pages
                    self.assertEqual(len(pages), 1)
                    labels = text(pages[0])
                    for title in datasets:
                        self.assertIn(title, labels)
                    for letter in "abcdef":
                        self.assertEqual(labels.count(f"({letter})"), 1)
                    self.assertEqual(labels.count("Budget(%)"), 6)
                    self.assertEqual(labels.count("Netprofit"), 2 if number <= 2 else 3)
                    self.assertEqual(labels.count("Callstof"), 2 if number <= 2 else 3)
                    self.assertEqual(labels.count("Solvetime"), 2 if number <= 2 else 0)

    def test_budget_pages(self):
        for number, datasets in ((1, ("FilmTrust", "NIPS")), (2, ("Facebook", "AstroPh"))):
            for ds in datasets:
                with self.subTest(dataset=ds):
                    pages = PdfReader(self.out / f"figure_{number}" / f"{ds}.pdf").pages
                    self.assertEqual(len(pages), 4)
                    self.assertIn("PACE" if number == 1 else "PACT", text(pages[0]))
                    for i, metric in enumerate(("Netprofit", "Callstof", "Solvetime"), 1):
                        self.assertIn(metric, text(pages[i]))

    def test_sensitivity_pages(self):
        for number, ds in ((3, "FilmTrust"), (4, "Facebook")):
            folder = self.out / f"figure_{number}"
            pages = PdfReader(folder / f"{ds}_sensitivity.pdf").pages
            self.assertEqual(len(pages), 9)
            for col, axis in enumerate(("epsilon", "price", "capacity")):
                with self.subTest(dataset=ds, parameter=axis):
                    column = PdfReader(folder / f"{ds}_{axis}.pdf").pages
                    self.assertEqual(len(column), 3)
                    for row in range(3):
                        self.assertEqual(pages[3 * row + col].get_contents().get_data(),
                                         column[row].get_contents().get_data())
                    self.assertIn("Netprofit", text(pages[3 + col]))
                    self.assertIn("Callstof", text(pages[6 + col]))
                    if axis == "price":
                        self.assertEqual("0.6*" in text(pages[col]), ds == "Facebook")


if __name__ == "__main__":
    unittest.main()
