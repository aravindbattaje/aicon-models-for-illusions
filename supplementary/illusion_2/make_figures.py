"""Illusion 2 SI figures from the committed data in data/.

    cd illusion_2 && uv run python ../supplementary/illusion_2/make_figures.py

Writes to figures/:
  SI_I2_central_ablation.{png,pdf}  central motion-luminance interconnection removed (luminance-side update);
                                    rows 0.75 / 1.55 Hz; columns with | without the interconnection.
                                    data/central_ablation.csv
  SI_I2_frequency.{png,pdf}         random-walk x rotation curves at 0.75 / 1.15 / 1.35 / 1.55 Hz and the
                                    random-walk trend over 0.65-1.75 Hz, n = 3 stimuli per frequency.
                                    data/frequency.csv; the plotted trend values go to SI_I2_frequency_slope.csv
Statistics are on log10 peak power shift; error bars and bands = SD over the 3 independent stimuli.
All frequencies are model values and are not comparable to experimental frequencies.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
INK, MUTED = "#0b0b0b", "#52514e"
C_COH, C_INC, C_FREQ = "#eb6834", "#2a78d6", "#2a78d6"
ROTS = [0, 30, 60, 120, 240]
ROT_COLORS = ["#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # ordinal blue ramp
EXAMPLE_FREQS = [0.75, 1.15, 1.35, 1.55]
# Figures are drawn at their final width in the SI, so that all text is set at the caption size (8 pt)
TEXTWIDTH = 170 / 25.4  # in; A4 with 2 cm margins
FS, FS_PANEL = 8, 12
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "legend.title_fontsize": FS,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def panel_letter(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS_PANEL, weight="bold",
            color=INK)


def save(fig, stem):
    # no bbox cropping: the PDF width must equal the width it is included at
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=200)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)


# ---- central ablation -------------------------------------------------------
FREQS = [0.75, 1.55]


def load_central():
    d = pd.read_csv(DATA / "central_ablation.csv")
    d["speed"] = d["speed_deg_s"].round(1)
    d["lps"] = np.log10(d["power_shift"])
    b0 = d[d.speed == 0].copy(); b0["condition"] = "incoherent"   # speed 0 is the same stimulus for both
    return pd.concat([d, b0])


def fig_central_ablation(b):
    def curve(f, setting, cond):
        g = b[(b.flicker == f) & (b.setting == setting) & (b.condition == cond)].groupby("speed").lps
        return g.mean(), g.std()

    fig, axs = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.4), sharex=True, sharey="row", layout="constrained")
    for r, f in enumerate(FREQS):
        for c, setting in enumerate(["default", "lum_off"]):
            ax = axs[r, c]
            for cond, col, lab in [("coherent", C_COH, "Coherent"), ("incoherent", C_INC, "Incoherent")]:
                m, sd = curve(f, setting, cond)
                ax.errorbar(m.index, 10 ** m, yerr=[10 ** m - 10 ** (m - sd), 10 ** (m + sd) - 10 ** m],
                            color=col, lw=1.6, marker="o", ms=3, capsize=2, label=lab)
            ax.set_yscale("log"); ax.set_ylim(0.8, 700)
            ax.axhline(1, color=MUTED, lw=0.8, ls=":")
        kind = "increaser-like" if f < 1 else "decreaser-like"
        axs[r, 0].set_ylabel(f"Peak power shift\n{f} Hz ({kind})")
    axs[0, 0].set_title("With interconnection")
    axs[0, 1].set_title("Without interconnection")
    for ax in axs[1]:
        ax.set_xlabel("Speed (deg/s)")
    axs[0, 0].legend(loc="upper left", frameon=False)
    save(fig, "SI_I2_central_ablation")


# ---- frequency variation ----------------------------------------------------
RW_NONZERO = [0.1, 0.2, 0.4, 0.75, 1.0, 1.5, 2.0]


def load_frequency():
    d = pd.read_csv(DATA / "frequency.csv")
    d["rotate_speed"] = d["rotate_speed"].round(2)
    d["randomwalk_speed"] = d["randomwalk_speed"].round(3)
    d["flicker_freq"] = d["flicker_freq"].round(4)
    d["log_ps"] = np.log10(d["power_shift"])
    return d


def rw_trend(g):
    """Random-walk trend of one stimulus repeat at one frequency: OLS slope of log10 power shift vs
    random-walk speed at rotation 0 over the non-zero random-walk levels (power shift at rw 0 is 1 by
    construction). Positive = silencing grows with random walk (increaser-like)."""
    r = g[(g.rotate_speed == 0) & g.randomwalk_speed.isin(RW_NONZERO)].sort_values("randomwalk_speed")
    assert len(r) == len(RW_NONZERO)
    return pd.Series(dict(rw_slope=np.polyfit(r.randomwalk_speed, r.log_ps, 1)[0],
                          static_oot_frac=g.static_oot.astype(str).str.lower().eq("true").mean()))


def de_panel(ax, g):
    m = g.groupby(["rotate_speed", "randomwalk_speed"]).log_ps.agg(["mean", "std"]).reset_index()
    for rot, col in zip(ROTS, ROT_COLORS):
        r = m[m.rotate_speed == rot].sort_values("randomwalk_speed")
        ax.plot(r.randomwalk_speed, 10 ** r["mean"], "-o", color=col, lw=2, ms=3.5, label=f"{rot} deg/s")
        sd = r["std"].fillna(0)
        ax.fill_between(r.randomwalk_speed, 10 ** (r["mean"] - sd), 10 ** (r["mean"] + sd), color=col, alpha=0.15, lw=0)
    ax.axhline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_yscale("log")


def fig_frequency(d):
    s = d.groupby(["flicker_freq", "repeat"]).apply(rw_trend).reset_index()
    # The static-phase check (power shift ~1 without motion) must hold everywhere in the shown range
    assert (s.static_oot_frac == 0).all(), "static-phase check fails inside the plotted range"
    n = s.groupby("flicker_freq").size()
    assert (n == 3).all(), f"expected n = 3 stimuli per frequency, got {n.to_dict()}"

    fig = plt.figure(figsize=(TEXTWIDTH, 4.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    axs = top.subplots(1, 4, sharey=True)
    for k, f in enumerate(EXAMPLE_FREQS):
        ax = axs[k]
        de_panel(ax, d[d.flicker_freq == f])
        ax.set_title(f"{f} Hz")
        ax.set_ylim(0.8, 1000)
        panel_letter(ax, "abcd"[k], x=-0.04 if k else -0.2)
    axs[0].set_ylabel("Peak power shift")
    top.supxlabel("Random walk magnitude (canvas widths/s)", fontsize=FS)
    top.legend(*axs[0].get_legend_handles_labels(), title="Fixed rotation", loc="outside right center",
               frameon=False)

    ax = bottom.add_subplot(bottom.add_gridspec(1, 8)[0, 1:7])
    a = s.groupby("flicker_freq").rw_slope.agg(["mean", "std"])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.errorbar(a.index, a["mean"], yerr=a["std"], fmt="-o", color=C_FREQ, lw=1.6, ms=3, capsize=2,
                label="Mean \u00b1 SD")
    ax.plot(s.flicker_freq, s.rw_slope, ".", color=MUTED, ms=3, label="Individual stimulus")
    ex = a.loc[EXAMPLE_FREQS]
    ax.plot(ex.index, ex["mean"], "o", ms=9, mfc="none", mec=INK, mew=1.2, label="Shown in a\u2013d")
    for k, f in enumerate(EXAMPLE_FREQS):
        ax.annotate("abcd"[k], (f, ex.loc[f, "mean"]), xytext=(7, 5), textcoords="offset points", color=INK)
    ax.text(0.01, 0.02, "+ Increaser-like", transform=ax.get_yaxis_transform(), ha="left", va="bottom", color=MUTED)
    ax.text(0.01, -0.02, "\u2212 Decreaser-like", transform=ax.get_yaxis_transform(), ha="left", va="top", color=MUTED)
    ax.set_xlabel("Flicker frequency (Hz)")
    ax.set_ylabel("Random-walk trend")
    ax.legend(frameon=False, loc="upper right")
    panel_letter(ax, "e", x=-0.08)
    save(fig, "SI_I2_frequency")
    a.to_csv(FIG / "SI_I2_frequency_slope.csv", float_format="%.4f")


if __name__ == "__main__":
    fig_central_ablation(load_central())
    fig_frequency(load_frequency())
