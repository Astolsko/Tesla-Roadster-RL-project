"""Signs that a run is going wrong. The launcher checks them all the time and stops the run on the serious ones."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Training, last

MAX_KL = 0.05
COLLAPSED_ENTROPY = -1.0      # per action: a spread below 0.09, when actions range from -1 to 1
STALLED_MINUTES = 5.0
MAX_MEMORY_GB = 18.0
SWAP_GROWTH_GB, MAX_SWAP_GROWTH_GB = 1.0, 4.0


@dataclass(frozen=True)
class Alert:
    name: str
    message: str
    serious: bool = False     # stop the run


def training_alerts(t: Training) -> list[Alert]:
    if len(t) == 0:
        return []
    found = []
    newest = t.mean.iloc[-1]
    # Counts tell a statistic that is missing from one that was reported as not a number.
    bad = [name for name in newest.index if not np.isfinite(newest[name]) and t.count[name].iloc[-1] > 0]
    if bad:
        found.append(Alert("not a number", f"{', '.join(bad)} at step {t.mean.index[-1]:,}", serious=True))

    kl = t.get("Diagnostics/Approx KL").tail(5)
    if (kl > MAX_KL).sum() >= 3:
        found.append(Alert("KL", f"above {MAX_KL} in {(kl > MAX_KL).sum()} of the last {len(kl)} summaries: the policy changes too fast"))

    success = t.get("Task/Success")
    if last(t.entropy(), 0.0) < COLLAPSED_ENTROPY and last(success, 0.0) < 0.5:
        found.append(Alert("entropy collapse", f"{last(t.entropy()):.2f} per action with {last(success, 0.0):.0%} success: it stopped exploring too early"))

    hacking = reward_without_success(t.get(t.reward_name), success)
    if hacking:
        found.append(Alert("reward without success", hacking))
    return found


def reward_without_success(reward: pd.Series, success: pd.Series, window: int = 10) -> str:
    """Reward rising while success stays flat is the sign of a reward that can be earned without doing the task."""
    if len(reward) < 2 * window or len(success) < 2 * window:
        return ""
    before, after = reward.iloc[-2 * window:-window], reward.iloc[-window:]
    gain = after.mean() - before.mean()
    noise = np.sqrt(before.var() / window + after.var() / window)
    progress = success.iloc[-window:].mean() - success.iloc[-2 * window:-window].mean()
    if gain > 0.05 and gain > 3 * noise and progress < 0.01 and success.iloc[-window:].mean() < 0.5:
        return f"reward rose by {gain:.2f} while success stayed at {success.iloc[-window:].mean():.0%}: check what is being rewarded"
    return ""


def system_alerts(s: pd.DataFrame, minutes_since_summary: float, players: int, expected_players: int) -> list[Alert]:
    found = []
    if minutes_since_summary > STALLED_MINUTES:
        found.append(Alert("stalled", f"no new steps for {minutes_since_summary:.0f} minutes", serious=True))
    if players < expected_players:
        found.append(Alert("Unity gone", f"only {players} of {expected_players} environment processes are running"))
    if len(s) == 0:
        return found
    if last(s["run_memory_gb"]) > MAX_MEMORY_GB:
        found.append(Alert("memory", f"the run uses {last(s['run_memory_gb']):.1f} GB, the limit is {MAX_MEMORY_GB:.0f}", serious=True))
    growth = last(s["swap_gb"]) - s["swap_gb"].iloc[0]
    recent = s[s["minutes"] >= s["minutes"].iloc[-1] - 10.0]["swap_gb"]
    if growth > SWAP_GROWTH_GB and recent.iloc[-1] > recent.iloc[0]:
        found.append(Alert("swap", f"grew by {growth:.1f} GB and is still growing", serious=growth > MAX_SWAP_GROWTH_GB))
    return found
