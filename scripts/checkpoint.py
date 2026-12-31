"""Transactional storage of completed observations for one study."""
from contextlib import contextmanager, closing
import hashlib
import json
from pathlib import Path
import sqlite3

from design import RANKING, ROOT
from records import FIELDS, SOLVER_FIELDS, check, solution_id
from snapshot import require_writable


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(data).hexdigest()


def identity(study, jobs, workers, binary, inputs):
    """Use content and design identifiers, independent of local paths."""
    sources = ("scripts/runner.py", "scripts/checkpoint.py", "scripts/records.py",
               "scripts/design.py", "scripts/snapshot.py", "data/sources.py",
               "configs/budget.yaml", f"configs/{study}.yaml")
    return {
        "ranking": RANKING,
        "schema": fingerprint([SOLVER_FIELDS, FIELDS]),
        "sources": fingerprint({name: (ROOT / name).read_text(encoding="utf8")
                                for name in dict.fromkeys(sources)}),
        "study": study,
        "workers": workers,
        "design": fingerprint([job.record() for job in jobs]),
        "solver": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "graphs": inputs,
    }


def checkpoint_directory(root):
    return root / ".pact-pace-checkpoints"


def path_for(folder):
    return checkpoint_directory(folder.parent) / (folder.name + ".sqlite3")


def validate(job, row, vector):
    if set(row) != set(FIELDS) or any(row[k] != value for k, value in job.record().items()):
        raise ValueError(f"Wrong measurement for {job}")
    if solution_id(vector) != row["solution_id"]:
        raise ValueError("Solution identifier does not match the allocation")
    check(row, vector)


class Checkpoint:
    def __init__(self, db, jobs):
        self.db = db
        self.jobs = jobs

    def put(self, index, item):
        row, vector = item
        validate(self.jobs[index], row, vector)
        payload = json.dumps([row, vector], separators=(",", ":"))
        with self.db:
            self.db.execute("INSERT INTO completed VALUES (?, ?, ?)",
                            (index, payload, fingerprint([index, payload])))

    def items(self):
        cursor = self.db.execute("SELECT position, payload, digest FROM completed ORDER BY position")
        for index, payload, digest in cursor:
            if not 0 <= index < len(self.jobs) or fingerprint([index, payload]) != digest:
                raise ValueError("Invalid checkpoint entry. Choose a fresh output directory.")
            row, vector = json.loads(payload)
            validate(self.jobs[index], row, vector)
            yield index, (row, vector)

    def ordered(self):
        count = 0
        for index, item in self.items():
            if index != count:
                raise ValueError("Missing measurement in checkpoint")
            yield item
            count += 1
        if count != len(self.jobs):
            raise ValueError("Incomplete study")


@contextmanager
def open_checkpoint(folder: Path, jobs, specification, resume):
    """One writer per study. Each row commits separately and survives process exit."""
    path = path_for(folder)
    require_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume and not path.is_file():
        raise ValueError("No checkpoint found. Start the study without --resume.")
    if not resume and path.exists():
        raise ValueError("An unfinished study exists. Use --resume or another --out directory.")
    with closing(sqlite3.connect(path, timeout=0)) as db:
        # Keep the lock across commits so a second runner cannot claim the same jobs.
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("PRAGMA synchronous=FULL")
        with db:
            db.execute("BEGIN EXCLUSIVE")
            if folder.exists():
                raise ValueError(f"Completed output already exists at {folder}")
            if resume:
                settings = db.execute("SELECT spec FROM settings").fetchall()
                if len(settings) != 1:
                    raise ValueError("Invalid checkpoint settings")
                saved = json.loads(settings[0][0])
                if not isinstance(saved, dict):
                    raise ValueError("Invalid checkpoint identity")
                differences = sorted(k for k in saved.keys() | specification.keys()
                                     if k not in saved or k not in specification
                                     or saved[k] != specification[k])
                if differences:
                    raise ValueError("Checkpoint mismatch in " + ", ".join(differences)
                                     + ". Restore the original settings or use another --out.")
            else:
                db.execute("CREATE TABLE settings (spec TEXT NOT NULL)")
                db.execute("INSERT INTO settings VALUES (?)", (json.dumps(specification),))
                db.execute("CREATE TABLE completed (position INTEGER PRIMARY KEY,"
                           " payload TEXT NOT NULL, digest TEXT NOT NULL)")
        yield Checkpoint(db, jobs)
    # Only remove this database once the final files have both been published.
    if folder.is_dir():
        path.unlink()
