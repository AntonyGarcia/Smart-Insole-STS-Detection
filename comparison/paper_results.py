"""Final results of the paper: the twelve reported detectors (the pressure rule B3 is scored but not reported), false alarms as total counts.

Recomputes, from saved outputs only (no retraining, no re-scoring):
  - exact total false alerts per detector (sum over the 11 held-out participants, mean over runs) and their range over runs;
  - Friedman / Kendall's W / Nemenyi CD over the 12 remaining detectors;
  - paired tests against HGB with Holm over the 11 other detectors, false alerts as counts per participant;
  - nested selection (B3 never won a fold, so the winners are unchanged; checked below), with totals;
  - the ten event models (average) and the rule-A detector against the HAR classifier B1;
  - DL - ML family means with false alerts as counts;
  - totals for the one-foot HGB analysis and the channel search.
FROC-area and AUC tests involve only the ten tuned models, so they are unchanged (results/tuned_comparison.md).

  python comparison/paper_results.py        writes results/paper_results.md and results/paper_totals.csv
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range

ROOT = Path(__file__).resolve().parents[1]
for folder in ("analysis", "baselines", "comparison"):
    sys.path.insert(0, str(ROOT / folder))
from events import PARTICIPANTS  # noqa: E402
from stats import paired_timing, participant_metrics, run_mean  # noqa: E402
from stats_tools import hodges_lehmann, holm, signed_rank_test  # noqa: E402
from test_tools import sign_flip  # noqa: E402

RES = ROOT / "results"
N, REFERENCE = len(PARTICIPANTS), "HGB"
ML = ["logreg", "svm_rbf", "rf", "xgb", "HGB"]
DL = ["cnn", "tcn", "lstm", "gru", "cnn_gru"]
PRESENT = ["B1", "LSTM_ramp"] + ML + DL
METRICS = {"f1": "F1", "sensitivity": "caught", "false": "false alerts (count)", "onset": "onset latency s"}
LOWER_IS_BETTER = {"false", "onset"}
lines: list[str] = []


def say(text: str = "") -> None:
    print(text, flush=True)
    lines.append(text)


def compare(title: str, differences: dict[str, np.ndarray], unit: str = "") -> None:
    raw, info = {}, {}
    for m, d in differences.items():
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        raw[m] = signed_rank_test(d, "two-sided")["p"]
        info[m] = (hodges_lehmann(d, 0.95, "two-sided"), len(d), int((d > 0).sum()), int((d < 0).sum()))
    adjusted = holm(raw)
    say(f"\n### {title} (exact signed-rank; HL [95 % CI]; Holm over {len(raw)}; n up / down)\n")
    for m, (c, n, up, down) in info.items():
        say(f"- {m}: {c['estimate']:+.3f}{unit} [{c['lo']:+.3f}, {c['hi']:+.3f}], p = {raw[m]:.4f}, Holm p = {adjusted[m]:.4f}"
            + (" *" if adjusted[m] < 0.05 else "") + f"; higher in {up}, lower in {down}" + ("" if n == N else f" (n = {n})"))


def main() -> None:
    parts, events = pd.read_csv(RES / "tuned_participants.csv"), pd.read_csv(RES / "tuned_events.csv")
    metrics = {m: participant_metrics(parts, events, m) for m in PRESENT}
    hours = parts[parts.detector == "B1"].minutes.sum() / 60

    say("# Results reported in the paper: 12 detectors, false alerts as counts\n")
    say(f"Recording time {hours:.3f} h (= {hours * 60:.1f} min). Totals: sum over participants per run, mean over runs.\n")
    say("| Detector | Runs | Caught % | Total false alerts | Range over runs | F1 | Onset s (median) | Before upright % |")
    say("|---|---|---|---|---|---|---|---|")
    desc = pd.read_csv(RES / "tuned_descriptive.csv").set_index("model")
    rows = []
    for m in PRESENT:
        g = metrics[m].groupby("run")
        total = g.false.sum()
        hits = g.hits.sum().mean()
        ev = g.events.sum().mean()
        row = {"model": m, "runs": len(total), "caught": 100 * hits / ev, "total_false": total.mean(), "false_min": total.min(),
               "false_max": total.max(), "f1": desc.loc[m, "f1"], "onset": desc.loc[m, "onset"], "before_upright": desc.loc[m, "before_upright"]}
        rows.append(row)
        say(f"| {m} | {row['runs']} | {row['caught']:.1f} | {row['total_false']:.2f} | {row['false_min']:.0f}–{row['false_max']:.0f} | "
            f"{row['f1']:.3f} | {row['onset']:.2f} | {row['before_upright']:.0f} |")
    totals = pd.DataFrame(rows)

    # --- omnibus over 12 -------------------------------------------------------------------------------
    say("\n## Friedman over the 12 detectors (participants as blocks)\n")
    for metric, label in METRICS.items():
        table = np.column_stack([run_mean(metrics[m], metric).to_numpy() for m in PRESENT])
        stat, p = friedmanchisquare(*table.T)
        ranks = np.mean([rankdata(r if metric in LOWER_IS_BETTER else -r) for r in table], axis=0)
        k = len(PRESENT)
        cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
        say(f"- **{label}**: χ²({k - 1}) = {stat:.1f}, p = {p:.3g}, W = {stat / (N * (k - 1)):.2f}; CD {cd:.2f}; ranks "
            + ", ".join(f"{PRESENT[i]} {ranks[i]:.1f}" for i in np.argsort(ranks)))

    # --- vs HGB, Holm over 11 --------------------------------------------------------------------------------
    others = [m for m in PRESENT if m != REFERENCE]
    say("\n## Against HGB (Holm over the 11 other detectors)")
    for metric, label in (("f1", "F1"), ("false", "False alerts per participant (count)"), ("onset", "Onset latency")):
        ref = run_mean(metrics[REFERENCE], metric)
        compare(f"{label}: detector − HGB", {m: (run_mean(metrics[m], metric) - ref).to_numpy() for m in others})
    d = {m: -paired_timing(events, REFERENCE, m).groupby(["participant", "run"]).d.median().groupby("participant").mean()
         .reindex(PARTICIPANTS).to_numpy() for m in others}
    compare("Alert time on stand-ups caught by both, participant median: detector − HGB", d, " s")
    share = {m: run_mean(metrics[m], "sensitivity").to_numpy() for m in PRESENT}
    flip = {m: sign_flip(share[m] - share[REFERENCE]) for m in others}
    adj = holm(flip)
    say("\n### Caught share vs HGB, sign-flip (p, Holm p)\n")
    say("- " + ", ".join(f"{m} {100 * np.mean(share[m] - share[REFERENCE]):+.1f} pp: {flip[m]:.3f} ({adj[m]:.3f})" for m in others))

    # --- nested selection ------------------------------------------------------------------------------------
    nested = pd.read_csv(RES / "tuned_nested.csv").set_index("rule")
    say("\n## Nested selection (winners from tuned_nested.csv)\n")
    held = {}
    for rule in nested.index:
        pick = dict(x.split(":") for x in nested.loc[rule, "by_fold"].split())
        assert "B3" not in pick.values(), f"B3 won a fold under rule {rule}: winners would change"
        cols = []
        for p in PARTICIPANTS:
            x = metrics[pick[p]]
            x = x[x.participant == p]
            cols.append([x.events.mean(), x.hits.mean(), x.false.mean(), x.onset.mean(), x.f1.mean(), x.lead.mean(), x.before_upright.mean()])
        a = held[rule] = dict(zip(["events", "hits", "false", "onset", "f1", "lead", "before"], np.array(cols).T))
        say(f"- {rule} ({', '.join(f'{k} {v}' for k, v in Counter(pick.values()).most_common())}): caught {100 * a['hits'].sum() / a['events'].sum():.1f} %, "
            f"total false {a['false'].sum():.2f}, missed {a['events'].sum() - a['hits'].sum():.1f}, "
            f"F1 {2 * a['hits'].sum() / (a['events'].sum() + a['hits'].sum() + a['false'].sum()):.3f}, onset {np.nanmedian(a['onset']):.2f} s, "
            f"lead {np.nanmedian(a['lead']):.2f} s, before upright (median of participants) {100 * np.nanmedian(a['before']):.0f} %")
    say("B3 won no fold under any rule, so removing it leaves every winner unchanged.")

    # --- against B1 ----------------------------------------------------------------------------------------------
    b1 = {k: run_mean(metrics["B1"], c).to_numpy() for k, c in (("f1", "f1"), ("false", "false"), ("onset", "onset"), ("before", "before_upright"))}
    say("\n## Against the HAR classifier B1\n")
    ten = {k: np.mean([run_mean(metrics[m], c).to_numpy() for m in ML + DL], axis=0)
           for k, c in (("f1", "f1"), ("false", "false"), ("onset", "onset"), ("before", "before_upright"))}
    say(f"Ten event models, per-participant mean over models: onset median {np.median(ten['onset']):.3f} s (mean {ten['onset'].mean():.3f}), "
        f"earlier than B1 in {(ten['onset'] < b1['onset']).sum()} of {N}; before upright median {100 * np.median(ten['before']):.0f} % "
        f"(B1 {100 * np.median(b1['before']):.0f} %); mean total false over models {totals.set_index('model').loc[ML + DL, 'total_false'].mean():.2f}; "
        f"mean F1 over models {totals.set_index('model').loc[ML + DL, 'f1'].mean():.3f}")
    compare("Ten event models (mean) − B1", {"F1": ten["f1"] - b1["f1"], "false alerts": ten["false"] - b1["false"],
                                              "onset latency s": ten["onset"] - b1["onset"]})
    a = held["A"]
    say(f"\nRule-A detector: earlier than B1 in {(a['onset'] < b1['onset']).sum()} of {N}")
    compare("Rule-A detector − B1", {"F1": a["f1"] - b1["f1"], "false alerts": a["false"] - b1["false"], "onset latency s": a["onset"] - b1["onset"]})
    compare("Best DL − best ML, both by rule A", {"F1": held["A_DL"]["f1"] - held["A_ML"]["f1"],
                                                    "false alerts": held["A_DL"]["false"] - held["A_ML"]["false"],
                                                    "onset latency s": held["A_DL"]["onset"] - held["A_ML"]["onset"]})

    # --- families ----------------------------------------------------------------------------------------------------
    say("\n## DL − ML, per-participant family means\n")
    for metric, label in METRICS.items():
        d = (np.mean([run_mean(metrics[m], metric).to_numpy() for m in DL], axis=0)
             - np.mean([run_mean(metrics[m], metric).to_numpy() for m in ML], axis=0))
        c, p = hodges_lehmann(d, 0.95, "two-sided"), signed_rank_test(d, "two-sided")["p"]
        say(f"- {label}: {c['estimate']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], p = {p:.4f}; difference of family totals "
            + (f"{totals.set_index('model').loc[DL, 'total_false'].mean() - totals.set_index('model').loc[ML, 'total_false'].mean():+.2f}"
               if metric == "false" else "–"))

    # --- one foot and channel search -----------------------------------------------------------------------------------
    feet = pd.read_csv(RES / "feet_hgb_participants.csv")
    say("\n## One foot against both feet (HGB) and channel search, totals\n")
    for ch, g in feet.groupby("channels", sort=False):
        say(f"- HGB {ch}: caught {100 * g.hits.sum() / g.events.sum():.1f} %, total false {g.false.sum():.2f}, "
            f"participants with any false alert {(g.false > 0).sum()}, F1 {2 * g.hits.sum() / (g.events.sum() + g.hits.sum() + g.false.sum()):.3f}, "
            f"onset median {g.onset.median():.2f} s")
    allf = feet[feet.channels == "all"].set_index("participant").reindex(PARTICIPANTS)
    compare("One foot − all channels, false alerts (count)", {f: (feet[feet.channels == f].set_index("participant").reindex(PARTICIPANTS).false
                                                                   - allf.false).to_numpy() for f in ("left", "right")})
    ga = pd.read_csv(RES / "ga_channels_participants.csv")
    for arm, g in ga.groupby("arm"):
        say(f"- channel search {arm}: caught {100 * g.hits.sum() / g.events.sum():.1f} %, total false {g.false.sum():.0f}, F1 "
            f"{2 * g.hits.sum() / (g.events.sum() + g.hits.sum() + g.false.sum()):.3f}, onset median {g.onset.median():.2f} s")

    totals.to_csv(RES / "paper_totals.csv", index=False)
    (RES / "paper_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
