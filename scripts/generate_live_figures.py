r"""Generate 300-DPI IEEE/Elsevier Journal-Style Figures (Times New Roman Bold) from Live LLM Traces.

Reads ``results/live_llm_benchmark.json`` produced by ``scripts/run_live_llm_benchmark.py``
and generates two publication-grade figures in ``assets/``:
    1. ``assets/live_llm_pareto_frontier.png``
    2. ``assets/live_llm_verification_harm_audit.png``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossverify.markov_theory import compute_phase_diagram_grid

FAMILY_STYLE = {
    "S1_SinglePass": {"color": "#1F4E79", "marker": "o", "label": "S1: Single-Pass (Real LLM)"},
    "S2_SelfConsistency": {"color": "#C55A11", "marker": "s", "label": "S2: Self-Consistency (SC@K)"},
    "S3_GenVerifyLoop": {"color": "#5B2C6F", "marker": "^", "label": "S3: Generator-Verifier Loop"},
    "S4_AdversarialDebateDAG": {"color": "#A93226", "marker": "D", "label": "S4: 3-Family Debate DAG"},
    "S5_ParetoAdaptiveRouter": {"color": "#0B6E4F", "marker": "P", "label": "S5: ParetoAdaptiveRouter (Ours)"},
}


def _apply_journal_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "font.weight": "bold",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.2,
            "axes.labelweight": "bold",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#111111",
            "axes.linewidth": 1.35,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 1.25,
            "ytick.major.width": 1.25,
            "xtick.major.size": 4.6,
            "ytick.major.size": 4.6,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.grid": True,
            "grid.color": "#94A3B8",
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "grid.linewidth": 0.75,
            "legend.edgecolor": "#111111",
            "legend.fancybox": False,
            "legend.framealpha": 0.96,
            "figure.facecolor": "#FFFFFF",
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _polish_journal_ax(ax: plt.Axes, *, bar_chart: bool = False) -> None:
    if bar_chart:
        ax.tick_params(axis="x", top=False, direction="out", length=3.5, width=1.2)
    for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lbl.set_fontfamily("Times New Roman")
        lbl.set_fontweight("bold")
    leg = ax.get_legend()
    if leg is not None:
        leg.get_frame().set_linewidth(1.1)
        leg.get_frame().set_edgecolor("#111111")
        for txt in leg.get_texts():
            txt.set_fontfamily("Times New Roman")
            txt.set_fontweight("bold")


def plot_live_pareto_frontier(data: Dict[str, Any], out_path: Path) -> None:
    cfgs = data["configurations"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # --- Panel (a): Empirical Token Cost vs Accuracy Pareto Frontier ---
    pareto_pts = sorted([c for c in cfgs if c["is_pareto_2d"]], key=lambda x: x["mean_tokens"])
    px = [p["mean_tokens"] for p in pareto_pts]
    py = [p["accuracy"] * 100.0 for p in pareto_pts]
    ax1.plot(px, py, color="#0B6E4F", lw=2.5, ls="-", zorder=3, label="Empirical Pareto Frontier")
    ax1.fill_between(px, py, min(c["accuracy"] * 100.0 for c in cfgs) - 3.0, color="#0B6E4F", alpha=0.07)

    seen_fams = set()
    for c in cfgs:
        fam = c["topology_family"]
        st = FAMILY_STYLE[fam]
        lbl = st["label"] if fam not in seen_fams else None
        seen_fams.add(fam)
        edge_col = "#B91C1C" if "[Harm]" in c["label"] else "#111111"
        sz = 165 if fam == "S5_ParetoAdaptiveRouter" else 98
        ax1.scatter(
            c["mean_tokens"],
            c["accuracy"] * 100.0,
            c=st["color"],
            marker=st["marker"],
            s=sz,
            edgecolors=edge_col,
            linewidths=1.6 if "[Harm]" in c["label"] else 1.15,
            zorder=6 if fam == "S5_ParetoAdaptiveRouter" else 4,
            label=lbl,
        )

    explicit_labels = {
        "S1_DeepSeekFlash_NoThink": (640, 49.3, "DeepSeek-Flash (NoThink)"),
        "S1_QwenFlash_NoThink": (580, 66.8, "Qwen3.8-Flash (NoThink)"),
        "S2_SC5_DeepSeekFlash": (1840, 55.2, "SC@5 DeepSeek-Flash"),
        "S1_MiniMax_M31": (940, 79.2, "MiniMax-M3.1"),
        "S1_MiMo_V26": (240, 88.8, "MiMo-V2.6-Flash"),
        "S5_ParetoRouter_Eco": (220, 95.8, "ParetoRouter-Eco (Ours)"),
        "S1_GLM53_FlashX": (360, 102.8, "GLM-5.3-FlashX"),
        "S5_ParetoRouter_Strict": (3420, 101.4, "ParetoRouter-Strict (Ours)"),
        "S3_DeepSeek_ToolGLMVer": (2320, 82.8, "DeepSeek + MicroCheck + GLM Ver"),
        "S4_HeteroDebate_3Family": (4220, 98.0, "3-Family Debate DAG"),
        "S3_MiniMax_WeakQwenCritic": (3650, 66.2, "MiniMax + Weak Critic [Harm]"),
        "S3_GLM53_WeakQwenCritic": (5250, 87.8, "GLM-5.3 + Weak Critic [Harm]"),
    }
    cfg_map = {c["config_id"]: c for c in cfgs}
    for cid, (tx, ty, short_txt) in explicit_labels.items():
        if cid in cfg_map:
            pt = cfg_map[cid]
            col = "#991B1B" if "Harm" in short_txt else ("#064E3B" if "Ours" in short_txt else "#111827")
            ax1.annotate(
                f"{short_txt}\n({pt['accuracy']*100:.1f}%, {pt['mean_tokens']:.0f} tok)",
                xy=(pt["mean_tokens"], pt["accuracy"] * 100.0),
                xytext=(tx, ty),
                fontsize=8.6,
                fontfamily="Times New Roman",
                fontweight="bold",
                color=col,
                arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.0, "alpha": 0.85},
            )

    ax1.set_xlim(120, 7680)
    ax1.set_ylim(45.0, 108.2)
    ax1.set_xlabel("Mean Reported Input + Output Tokens per Task")
    ax1.set_ylabel("Exact Deterministic Oracle Accuracy (%)")
    ax1.set_title("(a) Live Multi-Family LLM Cost–Accuracy Pareto Frontier (N = 45)")
    ax1.legend(loc="lower right", fontsize=8.8)
    _polish_journal_ax(ax1)

    # --- Panel (b): Stratified Easy / Medium / Hard Accuracy ---
    sel_ids = [
        ("S1_DeepSeekFlash_NoThink", "DeepSeek\nSinglePass"),
        ("S2_SC5_DeepSeekFlash", "DeepSeek\nSC@5 Vote"),
        ("S1_GLM53_FlashX", "GLM-5.3\nSinglePass"),
        ("S3_GLM53_WeakQwenCritic", "GLM-5.3 +\nWeak Critic"),
        ("S4_HeteroDebate_3Family", "3-Family\nDebate DAG"),
        ("S5_ParetoRouter_Eco", "Router-Eco\n(Ours)"),
        ("S5_ParetoRouter_Strict", "Router-Strict\n(Ours)"),
    ]
    sel_cfgs = [(cfg_map[cid], lbl) for cid, lbl in sel_ids if cid in cfg_map]
    x = np.arange(len(sel_cfgs))
    w = 0.25
    e_vals = [c["accuracy_by_difficulty"]["easy"] * 100.0 for c, _ in sel_cfgs]
    m_vals = [c["accuracy_by_difficulty"]["medium"] * 100.0 for c, _ in sel_cfgs]
    h_vals = [c["accuracy_by_difficulty"]["hard"] * 100.0 for c, _ in sel_cfgs]

    ax2.bar(x - w, e_vals, width=w, color="#4F81BD", edgecolor="#111111", lw=0.95, label="Easy Stratum (15)")
    ax2.bar(x, m_vals, width=w, color="#8064A2", edgecolor="#111111", lw=0.95, hatch="//", label="Medium Stratum (15)")
    ax2.bar(x + w, h_vals, width=w, color="#0B6E4F", edgecolor="#111111", lw=0.95, label="Hard Stratum (15)")

    for idx, (c, _) in enumerate(sel_cfgs):
        ax2.text(
            idx,
            max(e_vals[idx], m_vals[idx], h_vals[idx]) + 1.8,
            f"Avg\n{c['accuracy']*100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontfamily="Times New Roman",
            fontweight="bold",
            color="#111111",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in sel_cfgs], fontsize=8.6)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Exact Oracle Accuracy (%)")
    ax2.set_title("(b) Difficulty-Stratified Live Accuracy Breakdown")
    ax2.legend(loc="lower right", fontsize=8.8)
    _polish_journal_ax(ax2, bar_chart=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_live_verification_harm_audit(data: Dict[str, Any], out_path: Path) -> None:
    audits: List[Dict[str, Any]] = data["markov_live_audits"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.0), gridspec_kw={"width_ratios": [1.06, 1.18]})

    # Rates and endpoint deltas come from the same set of tasks for each configuration.
    box_positions = {
        "S3_DeepSeek_ToolGLMVer": (0.07, 0.09),
        "S3_MiniMax_ToolGLMVer": (0.07, 0.56),
        "S3_DeepSeek_WeakQwenCritic": (0.25, 0.24),
        "S3_GLM53_WeakQwenCritic": (0.40, 0.42),
        "S3_MiniMax_WeakQwenCritic": (0.42, 0.69),
    }

    for aud in audits:
        al = aud["alpha_false_rejection"]
        be = aud["beta_false_acceptance"]
        gain = aud["net_gain_pp"]
        is_neg = gain < 0
        mk = "X" if is_neg else "P"
        col = "#B91C1C" if is_neg else "#065F46"
        ax1.scatter(al, be, s=175, c=col, marker=mk, edgecolors="white", linewidths=1.5, zorder=8)
        short = (
            aud["config_id"]
            .replace("S3_", "")
            .replace("_WeakQwenCritic", " + WeakCritic")
            .replace("_ToolGLMVer", " + ToolGLMVer")
        )
        bx, by = box_positions.get(aud["config_id"], (0.35, 0.50))
        ax1.annotate(
            rf"{short}" + "\n" + rf"($\mathbf{{\Delta}}={gain:+.1f}$ pp, $\hat{{\alpha}}={al:.2f}$, $\hat{{\beta}}={be:.2f}$)",
            xy=(al, be),
            xytext=(bx, by),
            fontsize=8.4,
            fontfamily="Times New Roman",
            fontweight="bold",
            color="#7F1D1D" if is_neg else "#064E3B",
            bbox={"boxstyle": "square,pad=0.26", "fc": "white", "ec": col, "lw": 1.25, "alpha": 0.95},
            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.15},
            zorder=9,
        )

    ax1.set_xlim(-0.03, 0.99)
    ax1.set_ylim(-0.03, 0.98)
    ax1.set_xlabel(r"Empirical Type-I False-Rejection Rate $\hat{\alpha} = P(\mathrm{reject} \mid \mathrm{Correct})$")
    ax1.set_ylabel(r"Empirical Type-II False-Acceptance Rate $\hat{\beta} = P(\mathrm{accept} \mid \mathrm{Incorrect})$")
    ax1.set_title("(a) Observed Rejection and Acceptance Errors by Configuration")
    _polish_journal_ax(ax1)

    # --- Panel (b): Before vs After Verification Accuracy + Exact Markov Formula Alignment ---
    labels = [
        a["config_id"]
        .replace("S3_", "")
        .replace("_WeakQwenCritic", "\n+ Weak Qwen Critic")
        .replace("_ToolGLMVer", "\n+ MicroCheck & GLM Ver")
        for a in audits
    ]
    y_pos = np.arange(len(audits))
    h = 0.28
    p0_v = [a["p0_empirical"] * 100.0 for a in audits]
    p1_v = [a["p1_empirical"] * 100.0 for a in audits]
    pt_v = [a["p1_markov_formula"] * 100.0 for a in audits]

    ax2.barh(
        y_pos + h,
        p0_v,
        height=h,
        color="#94A3B8",
        edgecolor="#111111",
        lw=1.0,
        hatch="//",
        label=r"Initial Single-Pass Accuracy $\hat{p}_0$",
    )
    bar_colors = ["#C0392B" if a["net_gain_pp"] < 0 else "#0B6E4F" for a in audits]
    ax2.barh(
        y_pos,
        p1_v,
        height=h,
        color=bar_colors,
        edgecolor="#111111",
        lw=1.0,
        label=r"Post-Verification Live $\hat{p}_1$ (Red: Harm, Green: Gain)",
    )
    ax2.scatter(
        pt_v,
        y_pos,
        color="#FFD700",
        edgecolors="#111111",
        linewidths=1.3,
        marker="D",
        s=58,
        zorder=7,
        label=r"Reconstructed from observed transition counts",
    )

    for i, a in enumerate(audits):
        delta = a["net_gain_pp"]
        tag = f"{delta:+.1f} pp ({a['n_corrupted_by_critic']} corrupted, {a['n_recovered_by_critic']} fixed)"
        ax2.text(
            max(p0_v[i], p1_v[i]) + 1.5,
            y_pos[i],
            tag,
            va="center",
            fontsize=8.6,
            fontfamily="Times New Roman",
            fontweight="bold",
            color="#991B1B" if delta < 0 else "#064E3B",
        )

    ax2.set_yticks(y_pos + h / 2)
    ax2.set_yticklabels(labels, fontsize=9.2)
    ax2.set_xlim(0, 146)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.45, len(audits) + 0.42)
    ax2.set_xlabel("Exact Deterministic Oracle Accuracy (%)")
    ax2.set_title("(b) Accuracy Before and After Review (N = 45)")
    ax2.legend(loc="upper right", fontsize=8.4, ncol=1)
    _polish_journal_ax(ax2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fresh_holdout_multifamily(mf_data: Dict[str, Any], out_path: Path) -> None:
    """Render 300-DPI 24-question out-of-suite multi-family & 3x2 guardrail x critic factorial figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.1), gridspec_kw={"width_ratios": [1.08, 1.18]})

    # Panel (a): 5-Family Single-Pass vs Zero-Refit Routing & Debate on 24 Unseen Holdout Questions
    sp = mf_data["single_pass_5_families"]
    rt = mf_data["zero_refit_routing_transfer"]

    sp_xs = [s["mean_tokens"] for s in sp]
    sp_ys = [s["accuracy"] * 100.0 for s in sp]
    ax1.scatter(
        sp_xs,
        sp_ys,
        s=115,
        c="#1B4F72",
        marker="o",
        edgecolors="#111111",
        linewidths=1.2,
        zorder=5,
        label="S1: Single-Pass (5 Live Families)",
    )

    # Smart non-overlapping placement for 5 single-pass + 3 routing points
    pts_to_label = []
    for s in sp:
        short = (
            s["model"]
            .replace("-flash", "")
            .replace("-m3.1", "-M3.1")
            .replace("-v2.6-pro", "-V2.6")
            .replace("qwen3.8", "Qwen3.8")
            .replace("deepseek", "DeepSeek")
            .replace("minimax", "MiniMax")
            .replace("mimo", "MiMo")
            .replace("glm-5.3", "GLM-5.3")
        )
        pts_to_label.append((s["mean_tokens"], s["accuracy"] * 100.0, f"{short} ({s['correct']}/24)", "#1B4F72"))

    pol_styles = {
        "S4_Debate_3Family": ("#A93226", "D", 130, "3-Family Debate DAG"),
        "S5_ParetoRouter_Eco_ZeroRefit": ("#0B6E4F", "P", 165, "Router-Eco [Zero-Refit]"),
        "S5_ParetoRouter_Strict_ZeroRefit": ("#065F46", "P", 165, "Router-Strict [Zero-Refit]"),
    }
    for r in rt:
        col, mk, sz, name_lbl = pol_styles[r["policy"]]
        ax1.scatter(
            r["mean_tokens"],
            r["accuracy"] * 100.0,
            s=sz,
            c=col,
            marker=mk,
            edgecolors="#111111",
            linewidths=1.3,
            zorder=7,
            label=name_lbl,
        )
        pts_to_label.append(
            (r["mean_tokens"], r["accuracy"] * 100.0, f"{name_lbl} ({r['correct']}/24)", col)
        )

    # Draw empirical Pareto frontier on 24-question holdout
    all_pts = [(m["mean_tokens"], m["accuracy"] * 100.0) for m in sp] + [
        (r["mean_tokens"], r["accuracy"] * 100.0) for r in rt
    ]
    all_pts_sorted = sorted(all_pts, key=lambda z: (z[0], -z[1]))
    front_pts: List[Tuple[float, float]] = []
    best_acc = -1.0
    for tx_p, ty_p in all_pts_sorted:
        if ty_p > best_acc + 1e-6:
            front_pts.append((tx_p, ty_p))
            best_acc = ty_p
    ax1.plot(
        [p[0] for p in front_pts],
        [p[1] for p in front_pts],
        color="#0F766E",
        lw=2.1,
        ls="-",
        zorder=4,
        label="Empirical Holdout Frontier",
    )

    max_x = max(p[0] for p in pts_to_label) * 1.25
    ax1.set_xlim(0, max_x)
    ax1.set_ylim(-4.0, 110.0)

    # Explicit non-overlapping offsets (dx, dy) in data coordinates for crisp journal typography
    custom_offsets = {
        "Qwen3.8": (420.0, 4.5),
        "DeepSeek": (480.0, -7.0),
        "MiniMax-M3.1": (420.0, -10.5),
        "GLM-5.3": (-980.0, 10.5),
        "MiMo-V2.6": (360.0, 8.5),
        "Router-Eco [Zero-Refit]": (280.0, -11.5),
        "Router-Strict [Zero-Refit]": (350.0, 5.5),
        "3-Family Debate DAG": (-1750.0, -11.5),
    }
    for px, py, txt, col in pts_to_label:
        dx, dy = 350.0, 5.0
        for k_pref, off_xy in custom_offsets.items():
            if txt.startswith(k_pref):
                dx, dy = off_xy
                break
        tx = max(120.0, min(max_x * 0.76, px + dx))
        ty = max(1.5, min(104.5, py + dy))
        ax1.annotate(
            txt,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=8.2,
            fontfamily="Times New Roman",
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 0.95, "alpha": 0.85},
        )

    ax1.set_xlabel("Mean Input + Output Tokens per Question (Unbatched)")
    ax1.set_ylabel("Exact Integer-Array Accuracy (%)")
    ax1.set_title("(a) 24-Question Holdout: 5 Families & Zero-Refit Routing")
    ax1.legend(loc="lower right", fontsize=8.3)
    _polish_journal_ax(ax1)

    # Panel (b): 3x2 Guardrail x Critic Factorial on DeepSeek & MiniMax (+ GLM + Qwen Probe)
    fac = mf_data["guardrail_x_critic_factorial"]
    pair_order = [
        ("deepseek-flash", "qwen3.8-flash", "DeepSeek +\nQwen Critic"),
        ("deepseek-flash", "glm-5.3-flash", "DeepSeek +\nGLM Critic"),
        ("minimax-m3.1-flash", "qwen3.8-flash", "MiniMax +\nQwen Critic"),
        ("minimax-m3.1-flash", "glm-5.3-flash", "MiniMax +\nGLM Critic"),
        ("glm-5.3-flash", "qwen3.8-flash", "GLM-5.3 +\nQwen Critic"),
    ]
    fac_lookup = {(r["generator"], r["critic"], r["guardrail"]): r for r in fac}
    xp = np.arange(len(pair_order))
    bw = 0.21

    base_vals = [fac_lookup[(g, c, "none")]["accuracy_before"] * 100.0 for g, c, _ in pair_order]
    none_vals = [fac_lookup[(g, c, "none")]["accuracy_after"] * 100.0 for g, c, _ in pair_order]
    micro_vals = [fac_lookup[(g, c, "microcheck_only")]["accuracy_after"] * 100.0 for g, c, _ in pair_order]
    cons_vals = [
        fac_lookup[(g, c, "microcheck_plus_consensus")]["accuracy_after"] * 100.0
        for g, c, _ in pair_order
    ]

    ax2.bar(xp - 1.5 * bw, base_vals, width=bw, color="#94A3B8", edgecolor="#111111", lw=0.95, hatch="//", label="Initial Single-Pass")
    b1 = ax2.bar(xp - 0.5 * bw, none_vals, width=bw, color="#B03A2E", edgecolor="#111111", lw=0.95, label="Review (No Guardrail)")
    b2 = ax2.bar(xp + 0.5 * bw, micro_vals, width=bw, color="#C55A11", edgecolor="#111111", lw=0.95, label="+ Structural MicroCheck")
    b3 = ax2.bar(xp + 1.5 * bw, cons_vals, width=bw, color="#0B6E4F", edgecolor="#111111", lw=0.95, label="+ MicroCheck & Consensus Lock")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.0,
                f"{round(v * 24 / 100.0):.0f}",
                ha="center",
                va="bottom",
                fontsize=7.7,
                fontfamily="Times New Roman",
                fontweight="bold",
                color="#111111",
            )

    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, _, lbl in pair_order], fontsize=8.8)
    ax2.set_ylim(0, 114.0)
    ax2.set_ylabel("Exact Holdout Accuracy (%) [Bar Tops Show Count / 24]")
    ax2.set_title("(b) Unconfounded Guardrail × Critic Factorial (N = 24)")
    ax2.legend(loc="lower right", fontsize=8.1, ncol=2)
    _polish_journal_ax(ax2, bar_chart=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    json_path = ROOT / "results" / "live_llm_benchmark.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    _apply_journal_style()
    plot_live_pareto_frontier(payload, ROOT / "assets" / "live_llm_pareto_frontier.png")
    plot_live_verification_harm_audit(payload, ROOT / "assets" / "live_llm_verification_harm_audit.png")
    mf_path = ROOT / "results" / "fresh_holdout_multifamily" / "benchmark.json"
    if mf_path.exists():
        mf_payload = json.loads(mf_path.read_text(encoding="utf-8"))
        plot_fresh_holdout_multifamily(
            mf_payload, ROOT / "assets" / "fresh_holdout_multifamily_transfer.png"
        )
