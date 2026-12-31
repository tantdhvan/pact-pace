"""Study definitions. An experimental unit is one solve at one seed or repetition."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("budget", "table_ii", "sensitivity")
OUTPUT = ROOT / "outputs"
SNAPSHOT = ROOT / "results"
RANKING = "binary64"


def config(name):
    if name not in STUDIES:
        raise ValueError(f"Unknown study: {name}")
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf8"))
    if name in ("budget", "table_ii") and cfg.get("ranking") != RANKING:
        raise ValueError(f"{name} requires binary64 ranking")
    return cfg


BASE = config("budget")
DATASETS = BASE["datasets"]
PERCENT = BASE["percent"]
REPEATS = BASE["repetitions"]
SEEDS = range(BASE["lyg_seeds"][0], BASE["lyg_seeds"][1] + 1)


@dataclass(frozen=True)
class Job:
    dataset: str
    method: str
    percent: float
    budget: int
    capacity: int
    price: float
    epsilon: float | None
    delta: str | None
    ranking: str
    repeat: int
    seed: int | None

    def record(self):
        return {k: "" if v is None else str(v) for k, v in asdict(self).items()}

    def numeric_delta(self):
        if self.delta is None:
            return None
        numerator, _, denominator = self.delta.partition("/")
        return float(numerator) / float(denominator or "1")

    def command(self, binary, data):
        if self.ranking != RANKING:
            raise ValueError("Only binary64 jobs can be executed")
        args = [str(binary), "--data-root", str(data), "--dataset", self.dataset,
                "--algorithm", self.method, "--budget", str(self.budget),
                "--capacity", str(self.capacity), "--price", str(self.price),
                "--ranking", RANKING]
        if self.epsilon is not None:
            args.extend(["--epsilon", str(self.epsilon)])
        if self.seed is not None:
            args.extend(["--seed", str(self.seed), "--delta", str(self.numeric_delta())])
        return args


def job(ds, method, pct, repeat):
    d = DATASETS[ds]
    # Percentages are specified in tenths. Keep half-up unit rounding integral.
    tenths = round(10 * pct)
    if tenths / 10 != pct:
        raise ValueError(f"Expected a percentage in tenths, got {pct}")
    budget = (tenths * d["capacity"] * d["n"] + 500) // 1000
    proposed = method in ("PACE", "PACT")
    return Job(ds, method, pct, budget, d["capacity"], BASE["price"],
               d["epsilon"] if proposed else None,
               BASE["lyg_delta"] if method == "LYG" else None, RANKING, repeat,
               SEEDS[repeat - 1] if method == "LYG" else None)


def sensitivity_points():
    """Expand the three curves. Their common reference is measured only once."""
    for ds, study in config("sensitivity").items():
        for pct in PERCENT:
            base = job(ds, study["method"], pct, 1)
            for axis in ("epsilon", "price", "capacity"):
                for value in study[axis]:
                    yield axis, value, replace(base, **{axis: value})


def grid(study):
    spec = config(study)
    if study == "sensitivity":
        for j in dict.fromkeys(x[2] for x in sensitivity_points()):
            for i in range(REPEATS):
                yield replace(j, repeat=i + 1)
    elif study in ("budget", "table_ii"):
        for ds, d in DATASETS.items():
            for pct in spec["percent"]:
                methods = spec["order"][ds] if study == "table_ii" else d["methods"]
                for m in methods:
                    for i in range(len(SEEDS) if m == "LYG" else REPEATS):
                        yield job(ds, m, pct, i + 1)
    else:
        raise ValueError(study)
