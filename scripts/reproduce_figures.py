import os, csv, statistics
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
FIGS = os.path.join(BASE, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rows = list(csv.DictReader(open(os.path.join(DATA, "asd_rseeg_45_fulltext.csv"), encoding="utf-8")))
assert len(rows) == 45

MOD_ORDER = [
    "Spectral Power & PAF",
    "Aperiodic & E/I Balance",
    "Complexity & Entropy",
    "EEG Microstates",
    "FC & Graph Topology",
    "Directed Functional Conn.",
    "ML, DL & Feature Fusion",
]
MOD_COLORS = {
    "Spectral Power & PAF":      "#0072B2",
    "Aperiodic & E/I Balance":   "#E69F00",
    "Complexity & Entropy":      "#009E73",
    "EEG Microstates":           "#CC79A7",
    "FC & Graph Topology":       "#56B4E9",
    "Directed Functional Conn.": "#D55E00",
    "ML, DL & Feature Fusion":   "#3B3B3B",
}
MOD_HATCH = {
    "Spectral Power & PAF":      "",
    "Aperiodic & E/I Balance":   "///",
    "Complexity & Entropy":      "...",
    "EEG Microstates":           "xxx",
    "FC & Graph Topology":       "\\\\\\",
    "Directed Functional Conn.": "+++",
    "ML, DL & Feature Fusion":   "---",
}

# ==============================================================================
# FIGURE 1: Updated counts (Spectral n=8, FC & Graph n=5!)
# ==============================================================================
fig, ax = plt.subplots(figsize=(10.9, 5.45), dpi=300)
ax.set_xlim(0, 10.9); ax.set_ylim(0, 5.45); ax.axis("off")

def box(x, y, w, h, title, items, fc="#F5F7FA", ec="#2B4C7E", title_fc="#2B4C7E", title_col="white",
        tfs=8.1, ifs=7.25, ls="-", lw=1.2, item_gap=0.255):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.09",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    hh = 0.42
    ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.03,rounding_size=0.09",
                                facecolor=title_fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3))
    ax.add_patch(plt.Rectangle((x - 0.02, y + h - hh - 0.02), w + 0.04, 0.14,
                               facecolor=title_fc, edgecolor="none", zorder=3))
    ax.text(x + w/2, y + h - hh/2, title, ha="center", va="center",
            fontsize=tfs, fontweight="bold", color=title_col, zorder=4)
    cy = y + h - hh - 0.25
    for it in items:
        ax.text(x + 0.12, cy, it, ha="left", va="center", fontsize=ifs, color="#1F2933", zorder=4)
        cy -= item_gap

box(0.16, 1.46, 2.74, 3.66, "1. Acquisition & Preprocessing", [
    "• Cohort: Age, sex, IQ, language",
    "• Comorbidities (ADHD, ID, epilepsy)",
    "• Medication & sedation status",
    "• Eye state: EO / EC / silent video",
    "• Density: 8–128 ch; fs: 128–5000 Hz",
    "• Reference: Avg., Cz, earlobes, REST",
    "• Artifacts: Blink, motion, scalp EMG",
    "• Cleaning: ICA (ICLabel), ASR, epochs",
    "• Source reconstruction (rare)",
    "• Standards: BIDS-EEG, COBIDAS",
], fc="#F2F6FC", ec="#1D4E89", title_fc="#1D4E89", item_gap=0.29)

box(3.72, 2.18, 3.46, 2.94, "2. Analytical Modalities (n = 45)", [
    "• Spectral Power & PAF (n = 8)  [δ–γ, PAF]",
    "• Aperiodic (1/f) & E/I Proxies (n = 7)  [fE/I]",
    "• Complexity & Entropy (n = 5)  [MSE, LZC]",
    "• EEG Microstates (n = 5)  [A–G, transitions]",
    "• FC & Graph Topology (n = 5)  [wPLI, HOFC]",
    "• Directed Functional Conn. (n = 6)  [DTF, PTE]",
    "• ML, DL & Feature Fusion (n = 9)  [SVM, GNN]",
], fc="#F3FAF7", ec="#0F6B5B", title_fc="#0F6B5B", item_gap=0.32)

ax.add_patch(FancyBboxPatch((3.72, 1.46), 3.46, 0.56, boxstyle="round,pad=0.02,rounding_size=0.07",
                            facecolor="#FFF8EB", edgecolor="#C27D0E", linewidth=1.0, linestyle="--", zorder=2))
ax.text(5.45, 1.83, "Cross-Cutting / Underrepresented Paradigms", ha="center", va="center",
        fontsize=6.9, fontweight="bold", color="#8A5700", zorder=3)
ax.text(5.45, 1.60, "PAC / CFC  •  dFC / HMM  •  Source-space  •  Foundation DL",
        ha="center", va="center", fontsize=6.15, color="#4A3600", zorder=3)

box(8.00, 1.46, 2.74, 3.66, "3. Clinical & Translational Goals", [
    "• Developmental maturation curves",
    "• Sex-by-diagnosis & normative w",
    "• Language & cognitive stratification",
    "• Sensory reactivity & RRB links",
    "• E/I & CNV biological subtyping",
    "• Drug target engagement",
    "   (arbaclofen, bumetanide, CBD)",
    "• Neuromodulation tracking",
    "   (rTMS, tDCS, neurofeedback)",
    "• Reproducible, ext.-val. prediction",
], fc="#FDF4F3", ec="#9E3A26", title_fc="#9E3A26", item_gap=0.29)

arr_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", lw=1.9, color="#4B5563", zorder=5)
ax.add_patch(FancyArrowPatch((2.98, 3.55), (3.64, 3.55), **arr_kw))
ax.add_patch(FancyArrowPatch((7.26, 3.55), (7.92, 3.55), **arr_kw))
ax.text(3.31, 3.76, "Cleaned\nrs-EEG", ha="center", va="bottom", fontsize=6.4, color="#374151", fontweight="bold")
ax.text(7.59, 3.76, "Features &\nModels", ha="center", va="bottom", fontsize=6.4, color="#374151", fontweight="bold")

ax.add_patch(FancyBboxPatch((0.16, 0.14), 10.58, 1.09, boxstyle="round,pad=0.03,rounding_size=0.08",
                            facecolor="#EEF2F6", edgecolor="#52606D", linewidth=1.0, zorder=2))
ax.text(5.45, 1.03, "Cross-Modality Signal Coupling: Shared Physiological & Mathematical Projections of the Same rs-EEG",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#243B53", zorder=3)
couplings = [
    ("Flatter 1/f slope / offset", "→ shifts relative β/γ power,\n   raises fine-scale entropy,\n   shortens microstate duration"),
    ("Higher α rhythm & PAF", "→ strengthens microstate C\n   stability & global α graph\n   efficiency across maturation"),
    ("Residual EMG / volume cond.", "→ inflates γ power, fine-scale\n   complexity, zero-lag FC & DTF,\n   and spurious ML features"),
]
for idx, (head, body) in enumerate(couplings):
    cx = 0.34 + idx * 3.49
    ax.add_patch(FancyBboxPatch((cx, 0.23), 3.24, 0.65, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor="white", edgecolor="#9FB3C8", linewidth=0.8, zorder=3))
    ax.text(cx + 0.11, 0.74, head, ha="left", va="center", fontsize=6.75, fontweight="bold", color="#102A43", zorder=4)
    ax.text(cx + 0.11, 0.45, body, ha="left", va="center", fontsize=6.25, color="#334E68", linespacing=1.22, zorder=4)

fig.savefig(os.path.join(FIGS, "fig1_taxonomy_rseeg.pdf"), bbox_inches="tight", pad_inches=0.08)
fig.savefig(os.path.join(FIGS, "fig1_taxonomy_rseeg.png"), bbox_inches="tight", pad_inches=0.08, dpi=300)
plt.close(fig)

# ==============================================================================
# FIGURE 2: Publication Year x Modality (tiawongsuwan = 2026 vol 16!)
# ==============================================================================
years = list(range(2019, 2027))
fig, ax = plt.subplots(figsize=(6.4, 3.85), dpi=300)
bottom = np.zeros(len(years))
for mod in MOD_ORDER:
    vals = np.array([sum(1 for r in rows if int(r["year"]) == y and r["primary_modality"] == mod) for y in years])
    ax.bar(years, vals, bottom=bottom, width=0.68, label=mod,
           color=MOD_COLORS[mod], edgecolor="white", linewidth=0.65,
           hatch=MOD_HATCH[mod], zorder=3)
    bottom += vals

for y, tot in zip(years, bottom):
    ax.text(y, tot + 0.35, f"{int(tot)}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1F2933")

ax.set_xticks(years); ax.set_xticklabels([str(y) for y in years], fontsize=8.5)
ax.set_ylabel("Number of Curated Studies", fontsize=9.0, fontweight="bold")
ax.set_xlabel("Publication Year (Issue Year)", fontsize=9.0, fontweight="bold")
ax.set_ylim(0, 24.4)
ax.set_title("Curated Peer-Reviewed ASD rs-EEG Corpus (n = 45; Not Exhaustive)", fontsize=9.5, fontweight="bold", pad=8)
ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#9AA5B1", zorder=0)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD2D9", fontsize=6.9)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig2_modality_years.pdf"), bbox_inches="tight", pad_inches=0.06)
fig.savefig(os.path.join(FIGS, "fig2_modality_years.png"), bbox_inches="tight", pad_inches=0.06, dpi=300)
plt.close(fig)

# ==============================================================================
# --- FIGURE 3 ---
fig, ax = plt.subplots(figsize=(7.6, 4.25), dpi=300)
y_pos = np.arange(len(MOD_ORDER))[::-1]
for yp, mod in zip(y_pos, MOD_ORDER):
    sub = [r for r in rows if r["primary_modality"] == mod]
    vals_sorted = sorted(sub, key=lambda r: (int(r["n_asd"]), r["bib_key"]))
    by_n = {}
    for r in vals_sorted: by_n.setdefault(int(r["n_asd"]), []).append(r)
    for nval, grp in by_n.items():
        offsets = [0.0] if len(grp) == 1 else np.linspace(-0.22, 0.22, len(grp))
        for off, r in zip(offsets, grp):
            is_int = int(r["is_intervention"]) == 1; is_shef = (r["cohort_id"] == "Sheffield")
            marker = "s" if is_int else ("D" if is_shef else "o")
            ec = "#B91C1C" if is_shef else "#111827"; lw = 1.15 if is_shef else 0.7
            fc = "#FEE2E2" if is_shef else MOD_COLORS[mod]
            ax.scatter(nval, yp + off, s=46 if is_int else 40, marker=marker, facecolor=fc, edgecolor=ec, linewidth=lw, alpha=0.92, zorder=4)
    raw_med = statistics.median([int(r["n_asd"]) for r in sub])
    ax.plot([raw_med, raw_med], [yp - 0.30, yp + 0.30], color="#111827", lw=2.3, zorder=5)
    seen = set(); dedup_n = []
    for r in sub:
        cid = r["cohort_id"]
        if cid in ("Sheffield", "GENDAAR"):
            if cid in seen: continue
            seen.add(cid)
        dedup_n.append(int(r["n_asd"]))
    ded_med = statistics.median(dedup_n)
    if abs(ded_med - raw_med) > 0.1:
        ax.plot([ded_med, ded_med], [yp - 0.30, yp + 0.30], color="#0072B2", lw=2.0, linestyle="--", zorder=5)
        if mod == "Spectral Power & PAF":
            ax.annotate("dedup 122", xy=(ded_med, yp + 0.28), xytext=(62, yp + 0.32),
                        fontsize=6.1, color="#0072B2", fontweight="bold", va="center", ha="center",
                        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=0.8),
                        bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec="#93C5FD", lw=0.6))
        else:
            ax.text(ded_med * 1.07, yp + 0.28, f"dedup {ded_med:g}", fontsize=6.1, color="#0072B2", fontweight="bold", va="bottom")
    ax.text(355, yp, f"n={len(sub)} | med {raw_med:g}", fontsize=6.7, va="center", ha="left", color="#334E68")

ax.annotate("4× Sheffield\n(n=28 reused)", xy=(27.2, 0.0), xytext=(11.0, 0.0),
            fontsize=6.0, color="#991B1B", fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec="#FCA5A5", lw=0.7))

ax.set_xscale("log"); ax.set_xlim(10, 335); ax.set_xticks([10, 20, 40, 80, 160, 300])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_yticks(y_pos); ax.set_yticklabels(MOD_ORDER, fontsize=8.0, fontweight="bold"); ax.tick_params(axis="y", pad=6)
ax.set_xlabel(r"Autistic Participants ($n_{\mathrm{ASD}}$, log scale)", fontsize=9.0, fontweight="bold")
ax.set_title("Autistic Sample Size Across All 45 Full-Text-Verified Studies", fontsize=9.4, fontweight="bold", pad=9)
ax.xaxis.grid(True, which="major", linestyle="--", alpha=0.45, color="#9AA5B1", zorder=0)
ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
handles = [
    Line2D([0],[0], marker="o", color="w", label="Observational / method", markerfacecolor="#6B7280", markeredgecolor="#111827", markersize=6.5),
    Line2D([0],[0], marker="s", color="w", label="Intervention trial (n=10)", markerfacecolor="#6B7280", markeredgecolor="#111827", markersize=6.5),
    Line2D([0],[0], marker="D", color="w", label="Sheffield 28-ASD reuse (n=5)", markerfacecolor="#FEE2E2", markeredgecolor="#B91C1C", markeredgewidth=1.1, markersize=6.2),
    Line2D([0],[0], color="#111827", lw=2.3, label="Raw median"),
    Line2D([0],[0], color="#0072B2", lw=2.0, ls="--", label="Dedup. median (Shef.+GENDAAR)"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD2D9", fontsize=6.4)
fig.subplots_adjust(left=0.35, right=0.80, bottom=0.22, top=0.90)
fig.savefig(os.path.join(FIGS, "fig3_sample_size_by_modality.pdf"), bbox_inches="tight", pad_inches=0.14)
fig.savefig(os.path.join(FIGS, "fig3_sample_size_by_modality.png"), bbox_inches="tight", pad_inches=0.14, dpi=300)
plt.close(fig)

# --- FIGURE 4 (CLEAN, ZERO CLIPPING, INLINE LEGEND/LABELS!) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.45), dpi=300, gridspec_kw={"width_ratios":[1.05, 1.28]})
reg_order = ["North America","Europe","East Asia","Middle East","South Asia","Oceania","SE Asia","S. America / Africa"]
c_cnt = Counter(r["cohort_region"] for r in rows); c_cnt["S. America / Africa"]=0; c_cnt["South Asia"]=c_cnt.get("South Asia",0)
a_cnt = Counter(r["author_region"] for r in rows); a_cnt["S. America / Africa"]=0
yr_rev = list(reversed(reg_order)); ya = np.arange(len(yr_rev)); h = 0.36
cv = [c_cnt[k] for k in yr_rev]; av = [a_cnt[k] for k in yr_rev]
ax1.barh(ya+h/2, cv, height=h, color="#0F6B5B", edgecolor="white", linewidth=0.5, label="Participant cohort region", zorder=3)
ax1.barh(ya-h/2, av, height=h, color="#9FB3C8", edgecolor="#486581", linewidth=0.5, hatch="///", label="First-author affiliation", zorder=3)
for y, cval, aval in zip(ya, cv, av):
    ax1.text(cval+0.25, y+h/2, f"{cval}", va="center", ha="left", fontsize=6.4, color="#991B1B" if cval==0 else "#064E3B", fontweight="bold")
    ax1.text(aval+0.25, y-h/2, f"{aval}", va="center", ha="left", fontsize=6.1, color="#334E68")
ax1.set_yticks(ya); ax1.set_yticklabels(yr_rev, fontsize=7.4); ax1.set_xlim(0, 17.8)
ax1.set_xlabel("Number of Studies (n = 45)", fontsize=8.5, fontweight="bold")
ax1.set_title("(a) Participant Cohort vs. Author Region", fontsize=9.1, fontweight="bold", pad=8)
ax1.xaxis.grid(True, linestyle="--", alpha=0.4, color="#9AA5B1", zorder=0); ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD2D9", fontsize=6.4)
ax1.text(0.98, 0.28, "Age strata (n = 45):\nInfant/Toddler: 1 (2%)\nEarly Child: 13 (29%)\nSchool/Adol: 20 (44%)\nAdults: 10 (22%)\nLifespan: 1 (2%)",
         transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.2, color="#1F2933",
         bbox=dict(boxstyle="round,pad=0.35", fc="#F2F6FC", ec="#B0C4DE", lw=0.7))

bin_items = [("Sampling rate (fs)","flag_fs"),("Artifact handling","flag_art"),("Reference electrode","flag_ref"),
             ("Channel count","flag_ch"),("Recording state (EO/EC)","flag_state"),("Sex / female count","flag_sex"),
             ("MCC / FDR / perm.","flag_mcc"),("Epilepsy screened/noted","flag_epi"),("Effect size reported","flag_eff")]
tier_specs = [
    ("Medication",   "med_tier",   [("Controlled_or_Excluded","#0072B2","Ctrl/excl."),("Reported_Only","#56B4E9","Rep."),("Not_Specified","#E5E7EB","NR")]),
    ("ID / MV",      "id_mv_tier", [("Included","#009E73","Incl."),("Excluded","#E69F00","Excl."),("Not_Specified","#E5E7EB","NR")]),
    ("Muscle / EMG", "emg_tier",   [("Dedicated","#991B1B","Ded."),("Routine_ICA_or_Pipeline","#D55E00","ICA/pipe."),("Not_Specified","#E5E7EB","NR")]),
]
labels_b = [lb for lb,_,_ in reversed(tier_specs)] + [""] + [lb for lb,_ in reversed(bin_items)]
yb = np.arange(len(labels_b))
for i, (lb, col) in enumerate(reversed(bin_items)):
    y = len(tier_specs) + 1 + i
    cnt = sum(1 for r in rows if r[col]=="True"); pct = 100.0*cnt/45.0
    ax2.barh(y, pct, height=0.66, color="#0072B2" if pct>=70 else "#E69F00", edgecolor="white", linewidth=0.5, zorder=3)
    ax2.text(pct+1.4, y, f"{cnt}/45 ({pct:.1f}%)", va="center", ha="left", fontsize=6.4, color="#1F2933")
for i, (lb, col, segs) in enumerate(reversed(tier_specs)):
    y = i; left = 0.0
    for val_key, scol, short_lb in segs:
        cnt = sum(1 for r in rows if r[col]==val_key); pct = 100.0*cnt/45.0
        if cnt > 0:
            ax2.barh(y, pct, left=left, height=0.66, color=scol, edgecolor="white", linewidth=0.6, zorder=3)
            tc = "white" if scol in ("#0072B2","#009E73","#D55E00","#991B1B") else "#1F2933"
            if pct >= 12.0:
                ax2.text(left+pct/2, y, f"{short_lb} {cnt}", va="center", ha="center", fontsize=5.7, fontweight="bold", color=tc)
            else:
                ax2.text(left+pct/2, y, f"{cnt}", va="center", ha="center", fontsize=5.5, fontweight="bold", color=tc)
        left += pct
    ax2.text(101.6, y, "n=45", va="center", ha="left", fontsize=5.8, color="#4B5563")

ax2.axhline(len(tier_specs), color="#CBD2D9", lw=0.8, ls="--")
ax2.set_yticks(yb); ax2.set_yticklabels(labels_b, fontsize=7.2); ax2.set_xlim(0, 121)
ax2.set_xlabel("% of Full-Text-Verified Studies (n = 45)", fontsize=8.5, fontweight="bold")
ax2.set_title("(b) Reporting & Operational-Tier Completeness", fontsize=9.1, fontweight="bold", pad=8)
ax2.xaxis.grid(True, linestyle="--", alpha=0.4, color="#9AA5B1", zorder=0); ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

# Compact legend below panel (b) replacing clipped footnote!
tier_handles = [
    Patch(facecolor="#0072B2", label="Med: Ctrl/excl."),
    Patch(facecolor="#56B4E9", label="Med: Rep. only"),
    Patch(facecolor="#009E73", label="ID/MV: Incl."),
    Patch(facecolor="#E69F00", label="ID/MV: Excl."),
    Patch(facecolor="#D55E00", label="EMG: ICA/pipe."),
    Patch(facecolor="#E5E7EB", edgecolor="#9CA3AF", lw=0.5, label="NR"),
]
ax2.legend(handles=tier_handles, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=3, frameon=True,
           facecolor="white", edgecolor="#CBD2D9", fontsize=5.9, handlelength=1.1, columnspacing=1.0)

fig.tight_layout(w_pad=2.8)
fig.subplots_adjust(bottom=0.21)
fig.savefig(os.path.join(FIGS, "fig4_cohort_and_reporting.pdf"), bbox_inches="tight", pad_inches=0.10)
fig.savefig(os.path.join(FIGS, "fig4_cohort_and_reporting.png"), bbox_inches="tight", pad_inches=0.10, dpi=300)
plt.close(fig)

print("Reproduced all 4 PDF/PNG figures from data/asd_rseeg_45_fulltext.csv")
