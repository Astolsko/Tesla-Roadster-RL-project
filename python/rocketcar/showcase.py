"""Chooses a few brains of a run for the app to carry, from untrained to final. The next `make build` puts them into the app,
where the M key shows them as a crowd without needing this repository.

    python -m rocketcar.showcase Drive_s1
"""
import argparse
import json
import shutil

import pandas as pd

from . import paths
from .data import brains
from .paths import Run

SHORT, LONG = (0, 1, 2, 5, 10), (0, 5, 10, 20, 60, 120)      # minutes; a run of a quarter of an hour or more is a long one


def choose(saved: pd.DataFrame, hard: pd.Series | None = None) -> pd.DataFrame:
    """
    The brain nearest to each of the times, and the last one. Times shortly before the end are left out: they would only show the last brain twice.
    Learning can be over between two of them. So with the held-out success after each number of steps, the brain that is closest to half of
    the starts is added, unless one of the others is on its way already.
    """
    total = saved["minutes"].max()
    wanted = {(saved["minutes"] - m).abs().idxmin() for m in (SHORT if total < 15 else LONG) if m <= 0.85 * total} | {saved.index[-1]}
    if hard is not None:
        rates = saved["steps"].map(hard)
        on_the_way = rates[(rates > 0.15) & (rates < 0.85)]
        if len(on_the_way) and not wanted & set(on_the_way.index):
            wanted.add((on_the_way - 0.5).abs().idxmin())
    return saved.loc[sorted(wanted)]


def chosen_from(run: Run) -> pd.DataFrame:
    """The brains of a run that its film, its pictures and the app show."""
    summary, level, hard = run.data / "eval_summary.csv", json.loads(run.meta.read_text())["level"], None
    if summary.exists():
        rows = pd.read_csv(summary).query("set == 'checkpoint' and tier == 'hard'")
        hard = (rows[rows["level"] == level] if "level" in rows else rows).set_index("step")["rate"]
    return choose(brains(run), hard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    run = Run(parser.parse_args().run)
    run.check_fit()
    level = json.loads(run.meta.read_text())["level"]
    chosen = chosen_from(run)
    folder = paths.ARTIFACTS / "showcase" / level
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("RocketCar-*.onnx"):
        old.unlink()
    for file in chosen["file"]:
        shutil.copy2(run.models / file, folder / file)
    (folder / "brains.json").write_text(run.listing(chosen.to_dict("records")))
    print(f"{len(chosen)} brains of {run.id} for {level}, from {chosen['minutes'].min():.0f} to {chosen['minutes'].max():.1f} minutes. `make build` puts them into the app.")


if __name__ == "__main__":
    main()
