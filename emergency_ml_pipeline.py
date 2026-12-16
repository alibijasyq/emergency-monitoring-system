#!/usr/bin/env python3
"""
Emergency Monitoring System (ESP32 + MQTT) - Assessment 2: data analysis and machine learning.

One script, end to end:
  1. simulate the sensor data stream of the Part-I system (water leak, MQ-2 gas, smoke)
     as many independent 120-second "episodes" (or read a CSV of the same layout: --data)
  2. clean it (range check, forward-fill, causal median filter) and build causal window features
  3. split BY EPISODE into train / test (no episode is ever in both)
  4. EDA: class balance, distributions, example episodes, correlation heat map (training data only)
  5. train Logistic Regression, Random Forest, Gradient Boosting (+ the fixed-threshold edge rule of Part I
     as a baseline); tune with 5-fold GroupKFold on the training episodes only
  6. evaluate once on the held-out test episodes: Accuracy / Precision / Recall / F1, confusion matrices,
     error analysis, Critical-alarm latency, permutation importance
  7. write every table (CSV/JSON) and figure (PNG) into --out

Run:   python emergency_ml_pipeline.py --out outputs
Needs: numpy pandas scikit-learn matplotlib   (versions are written to outputs/run_config.json)
"""
import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
EP_LEN = 120                      # seconds per episode, sampled at 1 Hz (Part I, section 5)
SCENARIOS = {"normal_quiet": 60, "benign_disturbance": 80, "water_leak": 70,
             "gas_leak": 70, "fire": 70, "multi_hazard": 50}      # 400 episodes
# Threat thresholds (Warning, Critical) applied to the TRUE physical quantity to create the label,
# and (as the edge rule of Part I) to the MEASURED signal on the ESP32.
THR = {"water": (20.0, 60.0), "gas": (300.0, 800.0), "smoke": (20.0, 50.0)}
ANALOG = ["water_leak_perc", "gas_ppm", "smoke_index"]
FEATURES = ["water_leak_perc", "gas_ppm", "smoke_index", "smoke_detected",
            "w_mean5", "g_mean5", "s_mean5", "w_delta5", "g_delta5", "s_delta5"]
PRETTY = {"water_leak_perc": "Water level (%)", "gas_ppm": "Gas (ppm)", "smoke_index": "Smoke index (%)",
          "smoke_detected": "Smoke flag (0/1)", "w_mean5": "Water, 5 s mean", "g_mean5": "Gas, 5 s mean",
          "s_mean5": "Smoke, 5 s mean", "w_delta5": "Water, 5 s change", "g_delta5": "Gas, 5 s change",
          "s_delta5": "Smoke, 5 s change", "threat_level": "Threat level (0-2)"}
CLASS_NAMES = ["Normal", "Warning", "Critical"]
CLASS_COL = ["#0072B2", "#E69F00", "#B2182B"]
RULE = "Edge threshold rule"
MODEL_COL = {RULE: "#8C8C8C", "Logistic Regression": "#AA4499",
             "Random Forest": "#117733", "Gradient Boosting": "#6CB4E4"}
SCEN_PRETTY = {"normal_quiet": "Normal, quiet", "benign_disturbance": "Benign disturbance",
               "water_leak": "Water leak", "gas_leak": "Gas leak", "fire": "Fire / smoke",
               "multi_hazard": "Multi-hazard"}
FIG_W = 6.2


# --------------------------------------------------------------------------------------------------
# 1. Simulation of the sensor stream
# --------------------------------------------------------------------------------------------------
def smoothstep(t, t0, rise):
    x = np.clip((t - t0) / rise, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def transient(t, t0, tau, amp):
    """Short benign disturbance (steam, cooking, dust): quick rise, exponential decay."""
    dt = t - t0
    return np.where(dt >= 0, amp * (1 - np.exp(-(dt + 1) / 1.5)) * np.exp(-dt / tau), 0.0)


def true_level(w, g, s):
    lv = np.zeros(len(w), dtype=int)
    for x, (lo, hi) in ((w, THR["water"]), (g, THR["gas"]), (s, THR["smoke"])):
        lv = np.maximum(lv, (x > lo).astype(int) + (x > hi).astype(int))
    return lv


def simulate_episode(ep_id, scenario, rng):
    T = EP_LEN
    t = np.arange(T)
    w_true = np.zeros(T)
    g_true = np.full(T, 100.0)            # clean-air MQ-2 baseline
    s_true = np.zeros(T)
    if scenario == "multi_hazard":
        hazards = list(rng.choice(["water", "gas", "smoke"], 2, replace=False))
    else:
        hazards = {"water_leak": ["water"], "gas_leak": ["gas"], "fire": ["smoke"]}.get(scenario, [])
    for h in hazards:
        t0, rise = rng.uniform(15, 50), rng.uniform(15, 70)
        if h == "water":
            w_true = smoothstep(t, t0, rise) * rng.uniform(30, 100)
        elif h == "gas":
            g_true = 100.0 + smoothstep(t, t0, rise) * (rng.uniform(250, 2000) - 100.0)
        else:
            s_true = smoothstep(t, t0, rise) * rng.uniform(25, 100)
    # benign ambient disturbances: they move the MEASURED signal only (true hazard stays below Warning)
    d_w, d_g, d_s = np.zeros(T), np.zeros(T), np.zeros(T)
    if scenario == "benign_disturbance":
        n_dist = int(rng.integers(1, 4))
    elif scenario == "normal_quiet":
        n_dist = 0
    else:
        n_dist = int(rng.random() < 0.25)
    for _ in range(n_dist):
        kind, t0 = str(rng.choice(["steam", "cooking", "dust"])), rng.uniform(8, T - 25)
        if kind == "steam":
            d_w += transient(t, t0, rng.uniform(4, 12), rng.uniform(8, 30))
        elif kind == "cooking":
            tau = rng.uniform(6, 15)
            d_g += transient(t, t0, tau, rng.uniform(100, 450))
            d_s += transient(t, t0, tau, rng.uniform(3, 12))
        else:
            d_s += transient(t, t0, rng.uniform(2, 5), rng.uniform(8, 28))
    y = true_level(w_true, g_true, s_true)
    # sensor model: gain error, offset, noise, MQ-2 cross-sensitivity to smoke
    gw, ow = rng.normal(1, 0.10), rng.normal(0, 2.0)
    gg, gs = rng.normal(1, 0.12), rng.normal(1, 0.10)
    water = gw * w_true + ow + rng.normal(0, 3.0, T) + d_w
    gas = gg * g_true + 6.0 * s_true + rng.normal(0, 1, T) * (10 + 0.06 * g_true) + d_g
    smoke = gs * s_true + rng.normal(0, 3.0, T) + d_s
    water, gas, smoke = np.clip(water, 0, 100), np.clip(gas, 0, 3000), np.clip(smoke, 0, 100)
    flag = (smoke > rng.uniform(25, 45)).astype(int)         # comparator output of the smoke module
    n_glitch = 0
    for arr, hi in ((water, 100.0), (gas, 3000.0), (smoke, 100.0)):    # ADC saturation glitches
        gl = rng.random(T) < 0.004
        arr[gl] = hi
        n_glitch += int(gl.sum())
    for arr in (water, gas, smoke):                                      # lost MQTT packets / failed reads
        arr[rng.random(T) < 0.006] = np.nan
    df = pd.DataFrame({"episode_id": ep_id, "scenario": scenario, "t_s": t,
                       "timestamp": 1718000000 + ep_id * 1000 + t,
                       "water_leak_perc": water.round(2), "gas_ppm": gas.round(1),
                       "smoke_index": smoke.round(2), "smoke_detected": flag,
                       "threat_level": y})
    return df, n_glitch


def simulate_dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    plan = [s for s, n in SCENARIOS.items() for _ in range(n)]
    rng.shuffle(plan)
    frames, glitches = [], 0
    for i, sc in enumerate(plan):
        f, ng = simulate_episode(i, sc, rng)
        frames.append(f)
        glitches += ng
    return pd.concat(frames, ignore_index=True), {"adc_glitches": glitches}


# --------------------------------------------------------------------------------------------------
# 2. Cleaning and causal feature engineering (deterministic: nothing here is fitted on data)
# --------------------------------------------------------------------------------------------------
def clean_and_engineer(raw):
    d = raw.sort_values(["episode_id", "t_s"]).reset_index(drop=True).copy()
    # (a) physical range check -> out-of-range readings become missing
    for c, (lo, hi) in {"water_leak_perc": (0, 100), "gas_ppm": (0, 3000), "smoke_index": (0, 100)}.items():
        d.loc[~d[c].between(lo, hi), c] = np.nan
    # (b) forward-fill short gaps inside an episode (uses the past only)
    for c in ANALOG:
        d[c] = d.groupby("episode_id")[c].ffill()
    # (c) causal median of the last 3 samples removes single-sample ADC glitches
    for c in ANALOG:
        d[c] = d.groupby("episode_id")[c].transform(lambda s: s.rolling(3, min_periods=1).median())
    # (d) causal window features: 5 s mean and 5 s change (episode-internal, past samples only)
    for c, k in zip(ANALOG, ["w", "g", "s"]):
        gc = d.groupby("episode_id")[c]
        d[f"{k}_mean5"] = gc.transform(lambda s: s.rolling(5, min_periods=1).mean())
        d[f"{k}_delta5"] = d[c] - gc.shift(5).fillna(gc.transform("first"))
    return d


# --------------------------------------------------------------------------------------------------
# Part I controller: fixed-threshold edge rule with 2-sample confirmation
# --------------------------------------------------------------------------------------------------
def prev_in_episode(mask, ep):
    return pd.Series(mask).groupby(ep).shift(1, fill_value=False).to_numpy(dtype=bool)


def edge_rule_levels(d):
    ep = d["episode_id"].to_numpy()
    w, g, s, f = (d["water_leak_perc"].to_numpy(), d["gas_ppm"].to_numpy(),
                  d["smoke_index"].to_numpy(), d["smoke_detected"].to_numpy())
    warn_raw = (w > THR["water"][0]) | (g > THR["gas"][0]) | (s > THR["smoke"][0]) | (f == 1)
    crit_raw = (w > THR["water"][1]) | (g > THR["gas"][1]) | (s > THR["smoke"][1])
    warn = warn_raw & prev_in_episode(warn_raw, ep)
    crit = crit_raw & prev_in_episode(crit_raw, ep)
    return np.where(crit, 2, np.where(warn, 1, 0))


def confirmed_critical(pred, ep):
    is2 = pred == 2
    return is2 & prev_in_episode(is2, ep)


def critical_latency(d, conf):
    """Per episode: delay (s) between the true first Critical sample and the first confirmed Critical output."""
    rows = []
    for e, g in d.groupby("episode_id", sort=False):
        idx = g.index.to_numpy()
        y, c, t = g["threat_level"].to_numpy(), conf[idx], g["t_s"].to_numpy()
        has_true, has_pred = (y == 2).any(), c.any()
        rows.append({"episode_id": e, "scenario": g["scenario"].iloc[0], "true_critical": bool(has_true),
                     "confirmed_alarm": bool(has_pred),
                     "delay_s": float(t[np.argmax(c)] - t[np.argmax(y == 2)]) if (has_true and has_pred) else np.nan})
    return pd.DataFrame(rows)


def latency_summary(lat, name):
    tc = lat[lat.true_critical]
    nc = lat[~lat.true_critical]
    dl = tc["delay_s"].dropna()
    return {"method": name, "episodes_with_critical": len(tc), "missed_critical_episodes": int((~tc.confirmed_alarm).sum()),
            "delay_median_s": dl.median(), "delay_p90_s": dl.quantile(0.9), "delay_max_s": dl.max(),
            "episodes_without_critical": len(nc), "false_critical_alarm_episodes": int(nc.confirmed_alarm.sum())}


# --------------------------------------------------------------------------------------------------
# Metrics and error analysis helpers
# --------------------------------------------------------------------------------------------------
def metric_row(name, y, p):
    mp, mr, mf, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average="macro", zero_division=0)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], average=None, zero_division=0)
    return ({"model": name, "accuracy": accuracy_score(y, p), "macro_precision": mp, "macro_recall": mr,
             "macro_f1": mf, "weighted_f1": f1_score(y, p, average="weighted"), "critical_recall": rc[2]},
            [{"model": name, "class": CLASS_NAMES[i], "precision": pr[i], "recall": rc[i], "f1": f1[i],
              "support": int(sup[i])} for i in range(3)])


def dist_to_transition(d):
    out = np.full(len(d), np.inf)
    for _, g in d.groupby("episode_id", sort=False):
        y = g["threat_level"].to_numpy()
        ch = np.flatnonzero(np.diff(y) != 0) + 1
        if len(ch):
            out[g.index.to_numpy()] = np.abs(np.arange(len(y))[:, None] - ch[None, :]).min(1)
    return out


DIST_BINS = [("0 s", 0, 0), ("1 s", 1, 1), ("2 s", 2, 2), ("3-5 s", 3, 5), ("6-10 s", 6, 10), (">10 s", 11, np.inf)]


# --------------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------------
def setup_style():
    f = globals().get("apply_figure_style")
    if f:
        f(sizes=(9, 8, 7))
    else:
        plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                             "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                             "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                             "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
                             "savefig.dpi": 300, "savefig.bbox": "tight"})


def panel_tag(ax, letter):
    f = globals().get("panel_letter")
    if f:
        f(ax, letter)
    else:
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def save_fig(fig, path):
    fig.savefig(path)
    rc = globals().get("render_check")
    if rc:
        found = {k: v for k, v in rc(fig, final_width_in=FIG_W, min_pt=7).items() if v}
        print(f"  [render_check] {Path(path).name}: {found if found else 'nothing found'}")
    plt.close(fig)


def shade_levels(ax, t, y):
    start = 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start]:
            ax.axvspan(t[start], t[i - 1] + 1, color=CLASS_COL[int(y[start])], alpha=0.13, lw=0)
            start = i


def class_legend(fig, y_anchor=1.0, title="True threat level:"):
    handles = [Patch(facecolor=CLASS_COL[i], alpha=0.35, label=CLASS_NAMES[i]) for i in range(3)]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, y_anchor), title=title,
               title_fontsize=8, alignment="center")


def fig_edge(d, lv, conf, ep_id, path):
    g = d[d.episode_id == ep_id]
    idx, t = g.index.to_numpy(), g["t_s"].to_numpy()
    fig, axes = plt.subplots(4, 1, figsize=(FIG_W, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 0.8], "hspace": 0.16})
    for ax, (c, lab, k) in zip(axes[:3], [("water_leak_perc", "Water level (%)", "water"),
                                           ("gas_ppm", "Gas (ppm)", "gas"),
                                           ("smoke_index", "Smoke index (%)", "smoke")]):
        shade_levels(ax, t, g["threat_level"].to_numpy())
        ax.plot(t, g[c], color="#222222", lw=1.1)
        ax.axhline(THR[k][0], color=CLASS_COL[1], ls="--", lw=0.9)
        ax.axhline(THR[k][1], color=CLASS_COL[2], ls="--", lw=0.9)
        ax.set_ylabel(lab)
        ax.margins(x=0, y=0.08)
    axes[0].text(EP_LEN - 1, THR["water"][0], "Warning threshold ", color=CLASS_COL[1], ha="right", va="bottom", fontsize=7)
    axes[0].text(EP_LEN - 1, THR["water"][1], "Critical threshold ", color=CLASS_COL[2], ha="right", va="bottom", fontsize=7)
    ax = axes[3]
    ax.step(t, lv[idx], where="post", color="#222222", lw=1.3)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_ylabel("Controller\nstate")
    ax.set_ylim(-0.3, 2.4)
    ax.set_xlabel("Time since start of the episode (s)")
    ax.set_xlim(0, EP_LEN)
    if conf[idx].any():
        tc = t[np.argmax(conf[idx])]
        for a in axes:
            a.axvline(tc, color="#222222", lw=0.9, ls=":")
        axes[0].annotate("Critical confirmed:\nvalves closed,\nsiren on", xy=(tc, axes[0].get_ylim()[1]),
                         xytext=(tc - 3, axes[0].get_ylim()[1] * 0.93), ha="right", va="top", fontsize=7)
    class_legend(fig, 1.02)
    save_fig(fig, path)


def fig_eda(tr, path):
    fig = plt.figure(figsize=(FIG_W, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    cnt = tr["threat_level"].value_counts().reindex([0, 1, 2]).to_numpy()
    ax.barh(CLASS_NAMES[::-1], cnt[::-1], color=CLASS_COL[::-1])
    for i, v in enumerate(cnt[::-1]):
        ax.text(v, i, f"  {v:,} ({100 * v / cnt.sum():.0f}%)", va="center", fontsize=7)
    ax.set_xlim(0, cnt.max() * 1.45)
    ax.set_xlabel("Samples in the training set")
    ax.set_title("Class balance")
    panel_tag(ax, "a")
    for pos, (c, lab, ttl, L) in zip([(0, 1), (1, 0), (1, 1)],
                                     [("water_leak_perc", "Water level (%)", "Water leak sensor", "b"),
                                      ("gas_ppm", "Gas (ppm)", "Gas sensor (MQ-2)", "c"),
                                      ("smoke_index", "Smoke index (%)", "Smoke sensor", "d")]):
        ax = fig.add_subplot(gs[pos])
        data = [tr.loc[tr.threat_level == k, c].dropna().to_numpy() for k in range(3)]
        bp = ax.boxplot(data, patch_artist=True, whis=(5, 95), showfliers=False, widths=0.6,
                        medianprops={"color": "#222222", "lw": 1.2})
        for patch, col in zip(bp["boxes"], CLASS_COL):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
            patch.set_linewidth(0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_ylabel(lab)
        ax.set_title(ttl)
        panel_tag(ax, L)
    save_fig(fig, path)


def fig_examples(ex, path):
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.6), sharex=True, gridspec_kw={"hspace": 0.38, "wspace": 0.3})
    spec = [("cooking", "gas_ppm", "Gas (ppm)", "gas", "Cooking spike, still Normal"),
            ("water", "water_leak_perc", "Water level (%)", "water", "Water leak"),
            ("gas", "gas_ppm", "Gas (ppm)", "gas", "Gas leak"),
            ("fire", "smoke_index", "Smoke index (%)", "smoke", "Fire")]
    for ax, L, (key, c, lab, k, ttl) in zip(axes.ravel(), "abcd", spec):
        g = ex[key]
        t = g["t_s"].to_numpy()
        shade_levels(ax, t, g["threat_level"].to_numpy())
        ax.plot(t, g[c], color="#222222", lw=1.1)
        ax.axhline(THR[k][0], color=CLASS_COL[1], ls="--", lw=0.9)
        ax.axhline(THR[k][1], color=CLASS_COL[2], ls="--", lw=0.9)
        ax.set_ylabel(lab)
        ax.set_title(ttl)
        ax.margins(x=0, y=0.08)
        panel_tag(ax, L)
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].text(EP_LEN - 1, THR["gas"][0], "Warning threshold ", color=CLASS_COL[1], ha="right", va="bottom", fontsize=7)
    class_legend(fig, 1.02)
    save_fig(fig, path)


def fig_heat(corr, path):
    names = [PRETTY[c] for c in corr.columns]
    fig, ax = plt.subplots(figsize=(FIG_W, 5.4))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.62 else "#222222")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Pearson correlation")
    cb.outline.set_visible(False)
    save_fig(fig, path)


def fig_metrics(mt, path):
    cols = [("accuracy", "Accuracy"), ("macro_precision", "Macro precision"), ("macro_recall", "Macro recall"),
            ("macro_f1", "Macro F1-score"), ("critical_recall", "Recall of Critical")]
    models = list(mt["model"])
    fig, ax = plt.subplots(figsize=(FIG_W, 3.0))
    n = len(models)
    offs = (np.arange(n) - (n - 1) / 2) * 0.13
    for j, m in enumerate(models):
        vals = [float(mt.loc[mt.model == m, c].iloc[0]) for c, _ in cols]
        ax.scatter(vals, np.arange(len(cols))[::-1] + offs[j], s=34, color=MODEL_COL[m], label=m, zorder=3,
                   edgecolor="white", linewidth=0.5)
    ax.set_yticks(np.arange(len(cols))[::-1])
    ax.set_yticklabels([l for _, l in cols])
    ax.set_xlabel("Score on the held-out test episodes (higher = better)")
    ax.grid(axis="x", color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.05, y=0.1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=4, handletextpad=0.2, columnspacing=0.9)
    save_fig(fig, path)


def fig_confusion(cms, path):
    names = list(cms)
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 5.4), gridspec_kw={"hspace": 0.45, "wspace": 0.38})
    for ax, L, nm in zip(axes.ravel(), "abcd", names):
        cm = np.asarray(cms[nm])
        rown = cm / cm.sum(1, keepdims=True)
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]:,}\n({100 * rown[i, j]:.1f}%)", ha="center", va="center", fontsize=7,
                        color="white" if rown[i, j] > 0.55 else "#222222")
        ax.set_xticks(range(3))
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticks(range(3))
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(nm)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        panel_tag(ax, L)
    save_fig(fig, path)


def fig_errors(dist_tab, scen_tab, imp, lat_plot, best, path):
    fig = plt.figure(figsize=(FIG_W, 5.8))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.55)
    # (a) error rate vs distance to the nearest true class change
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(DIST_BINS))
    for m in (RULE, best):
        s = dist_tab[dist_tab.model == m]
        ax.plot(x, 100 * s["error_rate"], marker="o", ms=4, color=MODEL_COL[m], lw=1.3, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in DIST_BINS], rotation=30, ha="right")
    ax.set_xlabel("Distance to nearest true class change")
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Errors sit at class changes")
    ax.margins(y=0.12)
    ax.legend(loc="upper right", handlelength=1.2)
    panel_tag(ax, "a")
    # (b) error rate by scenario
    ax = fig.add_subplot(gs[0, 1])
    order = list(SCEN_PRETTY)
    yy = np.arange(len(order))[::-1]
    for m, off in ((RULE, 0.14), (best, -0.14)):
        s = scen_tab[scen_tab.model == m].set_index("scenario").reindex(order)
        ax.scatter(100 * s["error_rate"], yy + off, s=26, color=MODEL_COL[m], zorder=3, edgecolor="white", linewidth=0.4)
    ax.set_yticks(yy)
    ax.set_yticklabels([SCEN_PRETTY[o] for o in order])
    ax.set_xlabel("Error rate (%)")
    ax.set_title("Error rate by scenario")
    ax.grid(axis="x", color="#DDDDDD", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.08, y=0.08)
    panel_tag(ax, "b")
    # (c) permutation importance
    ax = fig.add_subplot(gs[1, 0])
    s = imp.sort_values("importance_mean").tail(8)
    ax.barh([PRETTY[f] for f in s["feature"]], s["importance_mean"], xerr=s["importance_std"],
            color=MODEL_COL[best], error_kw={"lw": 0.8, "capsize": 2})
    ax.set_xlabel("Drop in macro F1 when permuted")
    ax.set_title(f"Feature importance ({best})")
    panel_tag(ax, "c")
    # (d) Critical detection delay per episode
    ax = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(0)
    for k, m in enumerate((RULE, best)):
        v = lat_plot[m].dropna().to_numpy()
        ax.scatter(rng.normal(k, 0.06, len(v)), v, s=9, alpha=0.45, color=MODEL_COL[m], edgecolor="none")
        ax.hlines(np.median(v), k - 0.3, k + 0.3, color="#222222", lw=1.8)
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Edge rule", best.replace(" ", "\n", 1)])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Alarm delay vs truth (s)")
    ax.set_title("Critical alarm delay")
    panel_tag(ax, "d")
    save_fig(fig, path)


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def model_specs():
    imp = ("impute", SimpleImputer(strategy="median"))
    return {
        "Logistic Regression": (Pipeline([imp, ("scale", StandardScaler()),
                                          ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
                                {"clf__C": [0.1, 1, 10]}),
        "Random Forest": (Pipeline([imp, ("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample",
                                                                        n_jobs=1, random_state=SEED))]),
                          {"clf__max_depth": [8, None], "clf__min_samples_leaf": [3, 10]}),
        "Gradient Boosting": (Pipeline([imp, ("clf", HistGradientBoostingClassifier(max_iter=150, early_stopping=False,
                                                                                    class_weight="balanced", random_state=SEED))]),
                              {"clf__learning_rate": [0.05, 0.15], "clf__max_leaf_nodes": [15, 31]}),
    }


def main(out, data_csv=None):
    t_start = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()

    # ---- data -------------------------------------------------------------------------------
    if data_csv:
        raw, meta = pd.read_csv(data_csv), {"adc_glitches": None}
    else:
        raw, meta = simulate_dataset()
        raw.to_csv(out / "emergency_sensor_dataset.csv", index=False)
    d = clean_and_engineer(raw)
    n_rows, n_ep = len(raw), raw["episode_id"].nunique()
    miss = raw[ANALOG].isna().mean().mul(100).round(2).to_dict()
    print(f"dataset: {n_rows} rows, {n_ep} episodes; missing % per channel {miss}; glitches {meta['adc_glitches']}")

    # ---- split BY EPISODE, before anything is fitted ---------------------------------------------
    ep_tab = d.groupby("episode_id")["scenario"].first()
    tr_ids, te_ids = train_test_split(ep_tab.index.to_numpy(), test_size=0.30, stratify=ep_tab.to_numpy(), random_state=SEED)
    assert not set(tr_ids) & set(te_ids)
    tr = d[d.episode_id.isin(tr_ids)].reset_index(drop=True)
    te = d[d.episode_id.isin(te_ids)].reset_index(drop=True)
    pd.DataFrame({"episode_id": np.r_[tr_ids, te_ids], "set": ["train"] * len(tr_ids) + ["test"] * len(te_ids)}) \
        .sort_values("episode_id").to_csv(out / "split_episodes.csv", index=False)
    X_tr, y_tr, g_tr = tr[FEATURES], tr["threat_level"].to_numpy(), tr["episode_id"].to_numpy()
    X_te, y_te = te[FEATURES], te["threat_level"].to_numpy()
    print(f"train: {len(tr_ids)} episodes / {len(tr)} rows; test: {len(te_ids)} episodes / {len(te)} rows")

    # ---- Part I: the edge rule on ALL episodes (system-level simulation) -----------------------------
    lv_all = edge_rule_levels(d)
    conf_all = lv_all == 2          # the rule already contains its own 2-sample confirmation
    lat_all = critical_latency(d, conf_all)
    rows = []
    for sc, g in lat_all.groupby("scenario"):
        tc, nc = g[g.true_critical], g[~g.true_critical]
        rows.append({"scenario": sc, "episodes": len(g), "with_true_critical": len(tc),
                     "missed_critical": int((~tc.confirmed_alarm).sum()),
                     "delay_median_s": tc["delay_s"].median(), "delay_p90_s": tc["delay_s"].quantile(0.9),
                     "no_true_critical": len(nc), "false_critical_alarms": int(nc.confirmed_alarm.sum())})
    edge_tab = pd.DataFrame(rows)
    edge_tab.to_csv(out / "edge_rule_simulation_by_scenario.csv", index=False)
    edge_all = latency_summary(lat_all, RULE + " (all 400 episodes)")
    pd.DataFrame([edge_all]).to_csv(out / "edge_rule_simulation_overall.csv", index=False)
    row_acc_all = accuracy_score(d["threat_level"], lv_all)
    print("edge rule, all episodes: row accuracy", round(row_acc_all, 4), edge_all)

    # ---- EDA (training episodes only) --------------------------------------------------------------
    cls_tab = (tr.groupby("threat_level")[ANALOG].agg(["mean", "median"]).round(2))
    cls_tab.columns = ["_".join(c) for c in cls_tab.columns]
    cls_tab.insert(0, "samples", tr["threat_level"].value_counts().sort_index())
    cls_tab.index = CLASS_NAMES
    cls_tab.to_csv(out / "eda_class_summary_train.csv")
    pd.DataFrame({"scenario": ep_tab.value_counts().index, "episodes_total": ep_tab.value_counts().values}) \
        .to_csv(out / "scenario_counts.csv", index=False)
    corr = tr[FEATURES + ["threat_level"]].corr(method="pearson")
    corr.to_csv(out / "correlation_matrix_train.csv")
    pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().reset_index())
    pairs.columns = ["a", "b", "r"]
    pairs["abs_r"] = pairs.r.abs()
    pairs.sort_values("abs_r", ascending=False).head(12).to_csv(out / "correlation_top_pairs_train.csv", index=False)
    print("train class counts:", tr["threat_level"].value_counts().sort_index().to_dict())
    print(cls_tab)

    def first_ep(df, scen, pred):
        for e, g in df[df.scenario == scen].groupby("episode_id"):
            if pred(g):
                return g.reset_index(drop=True)
        raise RuntimeError(f"no example for {scen}")
    ex = {"cooking": first_ep(tr, "benign_disturbance", lambda g: g.threat_level.max() == 0 and g.gas_ppm.max() > 350),
          "water": first_ep(tr, "water_leak", lambda g: g.threat_level.max() == 2),
          "gas": first_ep(tr, "gas_leak", lambda g: g.threat_level.max() == 2),
          "fire": first_ep(tr, "fire", lambda g: g.threat_level.max() == 2)}
    ep_fig1 = None
    for e, g in d[d.scenario == "multi_hazard"].groupby("episode_id"):
        crit_ch = sum([int(g.water_leak_perc.max() > THR["water"][1]), int(g.gas_ppm.max() > THR["gas"][1]),
                       int(g.smoke_index.max() > THR["smoke"][1])])
        if crit_ch >= 2 and conf_all[g.index.to_numpy()].any() and g.gas_ppm.max() > 800 and g.smoke_index.max() > 50:
            ep_fig1 = e
            break
    print("figure-1 episode:", ep_fig1)
    fig_edge(d, lv_all, conf_all, ep_fig1, out / "fig1_edge_controller_simulation.png")
    fig_eda(tr, out / "fig2_eda_distributions.png")
    fig_examples(ex, out / "fig3_example_episodes.png")
    fig_heat(corr, out / "fig4_correlation_heatmap.png")

    # ---- training: tuning with GroupKFold on the TRAIN episodes only --------------------------------------
    fitted, cv_rows = {}, []
    for name, (pipe, grid) in model_specs().items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=2, refit=True)
        gs.fit(X_tr, y_tr, groups=g_tr)
        i = gs.best_index_
        cv_rows.append({"model": name, "best_params": json.dumps({k.replace("clf__", ""): v for k, v in gs.best_params_.items()}),
                        "cv_macro_f1_mean": gs.cv_results_["mean_test_score"][i], "cv_macro_f1_std": gs.cv_results_["std_test_score"][i],
                        "configs_tried": len(gs.cv_results_["params"]), "fit_seconds": round(time.time() - t0, 1)})
        fitted[name] = gs.best_estimator_
        print(f"{name}: CV macro-F1 {cv_rows[-1]['cv_macro_f1_mean']:.4f} +/- {cv_rows[-1]['cv_macro_f1_std']:.4f} {gs.best_params_}")
    cv_tab = pd.DataFrame(cv_rows)
    cv_tab.to_csv(out / "cv_results.csv", index=False)
    best_name = cv_tab.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]["model"]   # chosen on CV, not on test
    print("best model by CV macro-F1:", best_name)

    # ---- single evaluation on the held-out test episodes ----------------------------------------------
    preds = {RULE: edge_rule_levels(te)}
    for name, est in fitted.items():
        preds[name] = est.predict(X_te)
    m_rows, pc_rows, cms, lat_tabs, lat_df = [], [], {}, [], {}
    ep_te = te["episode_id"].to_numpy()
    for name, p in preds.items():
        r, pc = metric_row(name, y_te, p)
        m_rows.append(r)
        pc_rows += pc
        cms[name] = confusion_matrix(y_te, p, labels=[0, 1, 2]).tolist()
        # same 2-sample confirmation for every method: built into the edge rule, applied here to the ML outputs
        lat_df[name] = critical_latency(te, (p == 2) if name == RULE else confirmed_critical(p, ep_te))
        lat_tabs.append(latency_summary(lat_df[name], name))
    mt = pd.DataFrame(m_rows)
    mt.to_csv(out / "metrics_test.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(out / "metrics_test_per_class.csv", index=False)
    pd.DataFrame(lat_tabs).to_csv(out / "critical_alarm_latency_test.csv", index=False)
    fa_rows = []
    for name, lat in lat_df.items():
        for sc, g in lat.groupby("scenario"):
            nc, tc = g[~g.true_critical], g[g.true_critical]
            fa_rows.append({"method": name, "scenario": sc, "episodes_with_critical": len(tc),
                            "missed_critical": int((~tc.confirmed_alarm).sum()),
                            "episodes_without_critical": len(nc), "false_critical_alarms": int(nc.confirmed_alarm.sum())})
    fa_tab = pd.DataFrame(fa_rows)
    fa_tab.to_csv(out / "critical_alarm_by_scenario_test.csv", index=False)
    print(fa_tab[fa_tab.false_critical_alarms > 0].to_string(index=False))
    json.dump(cms, open(out / "confusion_matrices_test.json", "w"), indent=1)
    print(mt.round(4).to_string(index=False))
    print(pd.DataFrame(lat_tabs).round(2).to_string(index=False))
    fig_metrics(mt, out / "fig5_metric_comparison.png")
    fig_confusion(cms, out / "fig6_confusion_matrices.png")

    # ---- error analysis -------------------------------------------------------------------------------------
    dist = dist_to_transition(te)
    d_rows, s_rows = [], []
    for name, p in preds.items():
        err = p != y_te
        for lab, lo, hi in DIST_BINS:
            m = (dist >= lo) & (dist <= hi)
            d_rows.append({"model": name, "distance_bin": lab, "rows": int(m.sum()), "errors": int(err[m].sum()),
                           "error_rate": err[m].mean() if m.any() else np.nan})
        for sc in SCEN_PRETTY:
            m = (te["scenario"] == sc).to_numpy()
            s_rows.append({"model": name, "scenario": sc, "rows": int(m.sum()), "errors": int(err[m].sum()),
                           "error_rate": err[m].mean()})
    dist_tab, scen_tab = pd.DataFrame(d_rows), pd.DataFrame(s_rows)
    dist_tab.to_csv(out / "error_by_distance_to_transition.csv", index=False)
    scen_tab.to_csv(out / "error_by_scenario.csv", index=False)
    share = {}
    for name, p in preds.items():
        err = p != y_te
        share[name] = {"errors": int(err.sum()), "share_within_5s_of_change": float(err[dist <= 5].sum() / max(err.sum(), 1)),
                       "share_rows_within_5s": float((dist <= 5).mean())}
    json.dump(share, open(out / "error_share_near_transitions.json", "w"), indent=1)
    print("error share near transitions:", share)

    # permutation importance (best model, test subsample)
    sub = np.random.default_rng(SEED).choice(len(te), 6000, replace=False)
    pi = permutation_importance(fitted[best_name], X_te.iloc[sub], y_te[sub], scoring="f1_macro", n_repeats=5,
                                random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
    imp.sort_values("importance_mean", ascending=False).to_csv(out / "permutation_importance_test.csv", index=False)
    lat_plot = {m: lat_df[m].set_index("episode_id")["delay_s"] for m in (RULE, best_name)}
    fig_errors(dist_tab, scen_tab, imp, lat_plot, best_name, out / "fig7_error_analysis.png")

    # ---- why the split is by episode: the leaky alternative (NOT used for any reported result) -----------
    rng = np.random.default_rng(SEED)
    rows_idx = rng.permutation(len(d))
    cut = int(0.7 * len(d))
    leaky = clone(fitted["Random Forest"]).fit(d.loc[rows_idx[:cut], FEATURES], d.loc[rows_idx[:cut], "threat_level"])
    p_leaky = leaky.predict(d.loc[rows_idx[cut:], FEATURES])
    y_leaky = d.loc[rows_idx[cut:], "threat_level"].to_numpy()
    leak = {"random_row_split_accuracy": accuracy_score(y_leaky, p_leaky),
            "random_row_split_macro_f1": f1_score(y_leaky, p_leaky, average="macro"),
            "episode_split_accuracy": float(mt.loc[mt.model == "Random Forest", "accuracy"].iloc[0]),
            "episode_split_macro_f1": float(mt.loc[mt.model == "Random Forest", "macro_f1"].iloc[0])}
    json.dump(leak, open(out / "leakage_demo_random_forest.json", "w"), indent=1)
    print("leakage demo:", leak)

    json.dump({"seed": SEED, "episodes": n_ep, "rows": n_rows, "train_episodes": len(tr_ids), "test_episodes": len(te_ids),
               "train_rows": len(tr), "test_rows": len(te), "missing_percent_raw": miss, "adc_glitches": meta["adc_glitches"],
               "features": FEATURES, "best_model_by_cv": best_name, "python": platform.python_version(),
               "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
               "matplotlib": matplotlib.__version__, "runtime_s": round(time.time() - t_start, 1)},
              open(out / "run_config.json", "w"), indent=1)
    print("done in", round(time.time() - t_start, 1), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data", default=None, help="optional CSV with the same columns instead of the simulator")
    a = ap.parse_args()
    main(a.out, a.data)
