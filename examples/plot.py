"""Plot the rolling mean episode return from an EXARL example run."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EXAMPLES = Path(__file__).resolve().parent
NAMES = ("exabooster", "exacartpole", "exach", "exacovid", "exawater")
LOG_PATTERN = "ExaLearner_Episodes*_Steps*_Rank*_memory_v1.log"


def latest_run(example):
    results = EXAMPLES / example.removeprefix("exa") / "results"
    logs = results.glob(f"EXP*/RUN*/{LOG_PATTERN}")
    latest = max(logs, key=lambda path: path.stat().st_mtime_ns, default=None)
    if latest is None:
        raise SystemExit(f"No training logs found under {results}")
    return latest.parent


def plot_rewards(directory, example):
    episodes = []
    for logfile in directory.glob(LOG_PATTERN):
        with logfile.open(newline="") as stream:
            for row in csv.reader(stream, delimiter=" ", skipinitialspace=True):
                if row and row[6] == "True":
                    episodes.append((float(row[0]), float(row[5])))

    if not episodes:
        raise SystemExit(f"No completed episodes found in {directory}")

    returns = pd.Series([reward for _, reward in sorted(episodes)])
    figure, axis = plt.subplots()
    axis.plot(range(1, len(returns) + 1), returns.rolling(25, min_periods=1).mean())
    axis.set(xlabel="Episode", ylabel="Mean return (last 25 episodes)", title=example)
    path = directory / "Reward_plot.png"
    figure.savefig(path)
    plt.close(figure)
    print(f"{len(returns)} completed episodes, mean return {returns.mean():.3g}, plot {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=NAMES)
    parser.add_argument("--run-dir", type=Path, help="plot a specific run directory")
    args = parser.parse_args()
    plot_rewards(args.run_dir or latest_run(args.example), args.example)
