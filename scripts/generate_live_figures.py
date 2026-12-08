"""Render 100% data-driven print-native WRM-style empirical figures (600 DPI, 194 mm width) for CrossVerify-Bench."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossverify import editorial_style as es


def _format_contrast_p_tag(entry: dict) -> str:
    """Format exact p-value annotation directly from persisted benchmark JSON fields."""
    holm_p = float(entry["holm_adjusted_p"])
    raw_p = float(entry["paired_exact_binomial_p"])
    fam = entry.get("holm_family", "")
    is_holm_sig = (fam != "exploratory_single_contrast") and (holm_p < 0.05)
    if fam == "exploratory_single_contrast":
        if raw_p < 0.001:
            return "p < 0.001"
        return f"p = {raw_p:.3f}"
    if holm_p < 0.001:
        return "p < 0.001*"
    if is_holm_sig:
        return f"p = {holm_p:.3f}*"
    if holm_p >= 0.9995:
        return "ns (p = 1.0)"
    return f"p = {holm_p:.3f}"


def build_fresh_holdout_figure(mf: dict, out_path: Path) -> None:
    """3-panel WRM figure: (a) reasoning budget vs routing, (b) 3x2 factorial matrix, (c) paired CIs."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 150.0 * es.MM))

    ax_a = fig.add_axes([0.075, 0.560, 0.375, 0.365])
    ax_b = fig.add_axes([0.640, 0.570, 0.335, 0.350])
    ax_c = fig.add_axes([0.320, 0.085, 0.655, 0.355])

    # --- (a) Cost vs accuracy with thinking-off -> thinking-on control (100% data-driven labels) ---
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Reasoning vs. routing (N = 24)", x_title=0.11, y=1.035)

    sp = {r["model"]: r for r in mf["single_pass_5_families"]}
    th = {r["model"]: r for r in mf["thinking_enabled_vs_disabled_control"]}
    rt = {r["policy"]: r for r in mf["zero_refit_routing_transfer"]}

    for m_id, short_name, off_xy in [
        ("qwen3.8-flash", "Qwen off", (240, 4.0)),
        ("deepseek-flash", "DeepSeek off", (260, -8.0)),
    ]:
        x0, y0 = sp[m_id]["mean_tokens"], sp[m_id]["accuracy"] * 100.0
        x1, y1 = th[m_id]["think_on_mean_tokens"], th[m_id]["think_on_accuracy"] * 100.0
        c0 = sp[m_id]["correct"]
        lbl_off = f"{short_name} ({c0}/24)" if short_name == "Qwen off" else f"{short_name} ({c0})"
        ax_a.scatter([x0], [y0], s=40, facecolors="white", edgecolors=es.C_SLATE, linewidths=1.5, zorder=5)
        ax_a.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="->", color=es.C_TEAL, lw=1.1, ls="--", shrinkA=4, shrinkB=4),
        )
        ax_a.text(x0 + off_xy[0], y0 + off_xy[1], lbl_off, fontsize=9.0, color=es.REF_LINE, va="center")

    think_pts = [
        (f"MiniMax ({sp['minimax-m3.1-flash']['correct']})", sp["minimax-m3.1-flash"]["mean_tokens"], sp["minimax-m3.1-flash"]["accuracy"] * 100.0, (120, 63.0), "left"),
        (f"GLM ({sp['glm-5.3-flash']['correct']})", sp["glm-5.3-flash"]["mean_tokens"], sp["glm-5.3-flash"]["accuracy"] * 100.0, (120, 91.5), "left"),
        (f"MiMo ({sp['mimo-v2.6-pro']['correct']})", sp["mimo-v2.6-pro"]["mean_tokens"], sp["mimo-v2.6-pro"]["accuracy"] * 100.0, (2350, 86.0), "left"),
        (f"DeepSeek* ({th['deepseek-flash']['think_on_correct']})", th["deepseek-flash"]["think_on_mean_tokens"], th["deepseek-flash"]["think_on_accuracy"] * 100.0, (150, 105.0), "left"),
        (f"Qwen* ({th['qwen3.8-flash']['think_on_correct']})", th["qwen3.8-flash"]["think_on_mean_tokens"], th["qwen3.8-flash"]["think_on_accuracy"] * 100.0, (3450, 105.0), "left"),
    ]
    for lbl, px, py, (tx, ty), ha_mode in think_pts:
        ax_a.scatter([px], [py], s=44, color=es.C_TEAL, edgecolors="white", linewidths=0.7, zorder=6)
        ax_a.annotate(
            lbl, xy=(px, py), xytext=(tx, ty),
            fontsize=9.0, color=es.C_TEAL, ha=ha_mode, va="center",
            arrowprops=dict(arrowstyle="-", color=es.C_TEAL, lw=0.75, shrinkA=1, shrinkB=3),
        )

    pol_specs = [
        ("S5_ParetoRouter_Eco_ZeroRefit", "Eco", es.C_BRONZE, "s", (2850, 71.0), "left"),
        ("S5_ParetoRouter_Strict_ZeroRefit", "Strict", es.C_BURGUNDY, "D", (4650, 95.5), "left"),
        ("S4_Debate_3Family", "Debate", es.C_PLUM, "^", (4450, 65.0), "left"),
    ]
    for pid, short_lbl, pcol, pmk, (tx, ty), ha_mode in pol_specs:
        px, py = rt[pid]["mean_tokens"], rt[pid]["accuracy"] * 100.0
        plbl = f"{short_lbl} ({rt[pid]['correct']})"
        ax_a.scatter([px], [py], s=50, color=pcol, marker=pmk, zorder=7)
        ax_a.annotate(
            plbl, xy=(px, py), xytext=(tx, ty),
            fontsize=9.0, color=pcol, ha=ha_mode, va="center",
            arrowprops=dict(arrowstyle="-", color=pcol, lw=0.75, shrinkA=1, shrinkB=3),
        )

    ax_a.set_xlim(0, 6800)
    ax_a.set_ylim(-6, 113)
    ax_a.set_xticks([0, 2000, 4000, 6000])
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Mean tokens per question")
    ax_a.set_ylabel("Exact-match accuracy (%)")

    # --- (b) 3x2 Guardrail x Critic matrix (counts / 24) ---
    es.style_panel_clean_heatmap(ax_b)
    es.add_panel_header(ax_b, "b", "Post-review count (/24)", x_title=0.14, y=1.045)

    rows_spec = [
        ("deepseek-flash", "qwen3.8-flash", "DeepSeek + Qwen"),
        ("deepseek-flash", "glm-5.3-flash", "DeepSeek + GLM"),
        ("minimax-m3.1-flash", "qwen3.8-flash", "MiniMax + Qwen"),
        ("minimax-m3.1-flash", "glm-5.3-flash", "MiniMax + GLM"),
        ("glm-5.3-flash", "qwen3.8-flash", "GLM-5.3 + Qwen"),
    ]
    fac_map = {(r["generator"], r["critic"], r["guardrail"]): r for r in mf["guardrail_x_critic_factorial"]}
    mat = np.zeros((len(rows_spec), 4), dtype=float)
    for ri, (gm, cm, _) in enumerate(rows_spec):
        mat[ri, 0] = fac_map[(gm, cm, "none")]["correct_before"]
        mat[ri, 1] = fac_map[(gm, cm, "none")]["correct_after"]
        mat[ri, 2] = fac_map[(gm, cm, "microcheck_only")]["correct_after"]
        mat[ri, 3] = fac_map[(gm, cm, "microcheck_plus_consensus")]["correct_after"]

    cmap = es.get_wine_cmap()
    ax_b.imshow(mat, cmap=cmap, vmin=10, vmax=25, aspect="auto")
    for ri in range(mat.shape[0]):
        for ci in range(mat.shape[1]):
            val = int(round(mat[ri, ci]))
            tcol = "white" if val >= 21 else es.INK
            ax_b.text(ci, ri, f"{val}", ha="center", va="center", fontsize=9.5, color=tcol)
    for k in range(mat.shape[0] + 1):
        ax_b.axhline(k - 0.5, color="white", lw=1.8)
    for k in range(mat.shape[1] + 1):
        ax_b.axvline(k - 0.5, color="white", lw=1.8)

    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["Init.", "None", "Micro", "Cons."], fontsize=9.2)
    ax_b.set_yticks(range(len(rows_spec)))
    ax_b.set_yticklabels([lbl for _, _, lbl in rows_spec], fontsize=9.2)

    # --- (c) 100% Data-driven paired contrasts with 95% bootstrap intervals ---
    es.style_panel_horizontal(ax_c)
    es.add_panel_header(ax_c, "c", "Paired accuracy contrasts on 24 items (95% bootstrap CI)", x_title=0.07, y=1.04)

    panel_entries = mf["paired_contrasts_panel"]
    color_by_id = {
        "qwen_think_vs_nothink": es.C_TEAL,
        "deepseek_think_vs_nothink": es.C_TEAL,
        "deepseek_glm_none_vs_init": es.C_BURGUNDY,
        "minimax_glm_none_vs_init": es.C_BLUE,
        "glm_qwen_consensus_vs_none": es.C_BRONZE,
        "strict_vs_debate": es.C_PLUM,
        "glm_qwen_none_vs_init": es.C_SLATE,
    }

    n_c = len(panel_entries)
    min_lo = min(float(e["delta_pp_bootstrap_95ci"][1]) for e in panel_entries)
    for idx, entry in enumerate(panel_entries):
        yp = n_c - 1 - idx
        mean_v, lo_v, hi_v = [float(x) for x in entry["delta_pp_bootstrap_95ci"]]
        p_str = _format_contrast_p_tag(entry)
        col = color_by_id.get(entry["id"], es.C_BLUE)
        is_hero = bool(entry.get("is_hero", False))
        bg = es.HERO_WASH if is_hero else (es.ROW_STRIPE if idx % 2 == 1 else "white")
        ax_c.axhspan(yp - 0.44, yp + 0.44, color=bg, zorder=0)
        ax_c.errorbar(
            [mean_v], [yp],
            xerr=[[max(0.0, mean_v - lo_v)], [max(0.0, hi_v - mean_v)]],
            fmt="o", color=col, markersize=5.2, lw=1.35, capsize=3.0, zorder=4,
        )
        if hi_v >= 92.0:
            ax_c.text(lo_v - 3.5, yp, p_str, fontsize=9.0, color=es.INK, va="center", ha="right")
        else:
            ax_c.text(hi_v + 2.5, yp, p_str, fontsize=9.0, color=es.INK, va="center", ha="left")

    ax_c.axvline(0.0, color=es.REF_LINE, ls="--", lw=0.9, zorder=2)
    ax_c.set_yticks(range(n_c))
    ax_c.set_yticklabels([e["label"] for e in reversed(panel_entries)], fontsize=9.2)
    ax_c.set_xlim(min(-30.0, min_lo - 6.0), 114.0)
    ax_c.set_ylim(-0.55, n_c - 0.45)
    ax_c.set_xlabel("Paired accuracy difference (percentage points; *Holm p < 0.05)")

    es.save_editorial_png(fig, out_path)


def build_live_pareto_figure(live: dict, out_path: Path) -> None:
    """2-panel WRM figure for archived N = 45 suite: (a) cost-accuracy, (b) difficulty strata."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 92.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.165, 0.385, 0.695])
    ax_b = fig.add_axes([0.640, 0.165, 0.335, 0.655])

    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Archived 45-task cost and accuracy", x_title=0.11, y=1.035)

    cfgs = {c["config_id"]: c for c in live["configurations"]}
    fam_style = {
        "S1_SinglePass": (es.C_BLUE, "o", "Single-pass"),
        "S2_SelfConsistency": (es.C_BRONZE, "s", "Self-consist."),
        "S3_GenVerifyLoop": (es.C_PLUM, "^", "Review-repair"),
        "S4_AdversarialDebateDAG": (es.C_SLATE, "D", "Debate"),
        "S5_ParetoAdaptiveRouter": (es.C_BURGUNDY, "P", "Router"),
    }
    seen = set()
    for c in live["configurations"]:
        tf = c["topology_family"]
        col, mk, flbl = fam_style[tf]
        lbl = flbl if tf not in seen else None
        seen.add(tf)
        ax_a.scatter([c["mean_tokens"]], [c["accuracy"] * 100.0], s=42, color=col, marker=mk, label=lbl, zorder=5)

    front = sorted([c for c in live["configurations"] if c["is_pareto_2d"]], key=lambda r: r["mean_tokens"])
    ax_a.plot([c["mean_tokens"] for c in front], [c["accuracy"] * 100.0 for c in front], color=es.C_TEAL, lw=1.7, zorder=4)

    # Data-driven labels placed clear of all scatter markers and legend (fixes P3-4)
    ann_specs = [
        ("S1_DeepSeekFlash_NoThink", "DeepSeek", (480, 48.5)),
        ("S1_QwenFlash_NoThink", "Qwen", (620, 68.5)),
        ("S1_MiniMax_M31", "MiniMax", (980, 79.5)),
        ("S5_ParetoRouter_Eco", "Eco", (140, 94.5)),
        ("S1_GLM53_FlashX", "GLM", (240, 103.5)),
        ("S5_ParetoRouter_Strict", "Strict", (3050, 102.5)),
        ("S4_HeteroDebate_3Family", "Debate", (4350, 88.0)),
        ("S3_MiniMax_WeakQwenCritic", "MiniMax+Qwen", (3850, 76.0)),
    ]
    for cid, short_name, (tx, ty) in ann_specs:
        c = cfgs[cid]
        px, py = c["mean_tokens"], c["accuracy"] * 100.0
        pct_str = f"{py:.0f}%" if abs(py - round(py)) < 0.05 else f"{py:.1f}%"
        if short_name == "Eco":
            txt = f"Eco\n({pct_str})"
        elif short_name != "MiniMax+Qwen":
            txt = f"{short_name} ({pct_str})"
        else:
            txt = short_name
        ax_a.annotate(
            txt, xy=(px, py), xytext=(tx, ty), fontsize=9.0, color=es.INK, va="center",
            arrowprops=dict(arrowstyle="-", color=es.REF_LINE, lw=0.65, shrinkA=1, shrinkB=4),
        )

    ax_a.set_xlim(0, 7200)
    ax_a.set_ylim(44, 108)
    ax_a.set_xticks([0, 2000, 4000, 6000])
    ax_a.set_xlabel("Mean tokens per task")
    ax_a.set_ylabel("Exact-match accuracy (%)")
    ax_a.legend(loc="lower right", ncol=1, fontsize=9.0, handletextpad=0.35, borderpad=0.1)

    # --- (b) Difficulty strata across 6 representative policies ---
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Accuracy by difficulty tier", x_title=0.13, y=1.125)

    sel_ids = [
        ("S5_ParetoRouter_Strict", "Router-Strict"),
        ("S1_GLM53_FlashX", "GLM-5.3"),
        ("S5_ParetoRouter_Eco", "Router-Eco"),
        ("S4_HeteroDebate_3Family", "3-Fam. Debate"),
        ("S3_MiniMax_WeakQwenCritic", "MiniMax + Qwen"),
        ("S1_DeepSeekFlash_NoThink", "DeepSeek"),
    ]
    n_s = len(sel_ids)
    y_idx = np.arange(n_s)
    h = 0.24
    for i in range(n_s):
        yp = n_s - 1 - i
        bg = es.HERO_WASH if i == 0 else (es.ROW_STRIPE if i % 2 == 1 else "white")
        ax_b.axhspan(yp - 0.44, yp + 0.44, color=bg, zorder=0)

    easy = [cfgs[cid]["accuracy_by_difficulty"]["easy"] * 100.0 for cid, _ in reversed(sel_ids)]
    med = [cfgs[cid]["accuracy_by_difficulty"]["medium"] * 100.0 for cid, _ in reversed(sel_ids)]
    hard = [cfgs[cid]["accuracy_by_difficulty"]["hard"] * 100.0 for cid, _ in reversed(sel_ids)]

    ax_b.barh(y_idx + h, easy, height=h, color=es.C_TEAL, label="Easy")
    ax_b.barh(y_idx, med, height=h, color=es.C_BLUE, label="Med.")
    ax_b.barh(y_idx - h, hard, height=h, color=es.C_BURGUNDY, label="Hard")

    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels([lbl for _, lbl in reversed(sel_ids)], fontsize=9.2)
    ax_b.set_xlim(0, 108)
    ax_b.set_ylim(-0.55, n_s - 0.45)
    ax_b.set_xlabel("Tier accuracy (%)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, columnspacing=0.65, handlelength=1.0)

    es.save_editorial_png(fig, out_path)


def build_live_harm_figure(live: dict, out_path: Path) -> None:
    """2-panel 100% data-driven WRM figure for review transitions on N = 45 tasks."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 88.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.175, 0.345, 0.685])
    ax_b = fig.add_axes([0.655, 0.175, 0.320, 0.645])

    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Observed reviewer errors", x_title=0.13, y=1.035)

    auds = {a["config_id"]: a for a in live["markov_live_audits"]}
    # Non-crossing callout placements clear of all dots (fixes P3-4)
    spec = [
        ("S3_DeepSeek_ToolGLMVer", "DS + Micro + GLM", es.C_TEAL, (0.04, 0.16), "left"),
        ("S3_MiniMax_ToolGLMVer", "MM + Micro + GLM", es.C_TEAL, (0.04, 0.52), "left"),
        ("S3_DeepSeek_WeakQwenCritic", "DS + Qwen", es.C_BLUE, (0.28, 0.30), "left"),
        ("S3_MiniMax_WeakQwenCritic", "MM + Qwen", es.C_BURGUNDY, (0.64, 0.35), "center"),
        ("S3_GLM53_WeakQwenCritic", "GLM + Qwen", es.C_BURGUNDY, (0.68, 0.04), "left"),
    ]
    for cid, lbl, col, (tx, ty), ha_mode in spec:
        a = auds[cid]
        al, be = a["alpha_false_rejection"], a["beta_false_acceptance"]
        ax_a.scatter([al], [be], s=48, color=col, zorder=5)
        ax_a.annotate(
            lbl, xy=(al, be), xytext=(tx, ty), fontsize=9.0, color=col, ha=ha_mode, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=1, shrinkB=4),
        )

    ax_a.set_xlim(-0.06, 0.94)
    ax_a.set_ylim(-0.05, 0.60)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax_a.set_xlabel(r"Explicit false-rejection $\hat{\alpha}$")
    ax_a.set_ylabel(r"Explicit false-acceptance $\hat{\beta}$")

    # --- (b) Data-driven dumbbell slope chart: initial p0 -> post-review p1 ---
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Before vs. after review (/45)", x_title=0.12, y=1.135)

    rows = [
        ("S3_DeepSeek_ToolGLMVer", "DeepSeek + Micro + GLM"),
        ("S3_DeepSeek_WeakQwenCritic", "DeepSeek + Qwen"),
        ("S3_MiniMax_ToolGLMVer", "MiniMax + Micro + GLM"),
        ("S3_MiniMax_WeakQwenCritic", "MiniMax + Qwen"),
        ("S3_GLM53_WeakQwenCritic", "GLM-5.3 + Qwen"),
    ]
    n_r = len(rows)
    n_tasks = int(live.get("num_tasks", 45))
    for idx, (cid, lbl) in enumerate(rows):
        yp = n_r - 1 - idx
        a = auds[cid]
        c0 = int(a.get("n_initial_correct", round(a["p0_empirical"] * n_tasks)))
        c1 = int(a.get("n_final_correct", round(a["p1_empirical"] * n_tasks)))
        rec_n = int(a["n_recovered_by_critic"])
        cor_n = int(a["n_corrupted_by_critic"])
        star = "*" if float(a["holm_adjusted_p"]) < 0.01 else ""
        delta_txt = f"+{rec_n} / -{cor_n}{star}"

        bg = es.HERO_WASH if c1 < c0 else (es.ROW_STRIPE if idx % 2 == 1 else "white")
        ax_b.axhspan(yp - 0.42, yp + 0.42, color=bg, zorder=0)
        col = es.C_BURGUNDY if c1 < c0 else es.C_TEAL
        ax_b.plot([c0, c1], [yp, yp], color=col, lw=2.0, zorder=3)
        ax_b.scatter([c0], [yp], s=40, facecolors="white", edgecolors=es.INK, linewidths=1.4, zorder=4,
                     label="Initial" if idx == 0 else None)
        ax_b.scatter([c1], [yp], s=44, color=col, zorder=5,
                     label="Reviewed" if idx == 0 else None)
        ax_b.text(max(c0, c1) + 1.2, yp, delta_txt, fontsize=9.0, color=es.INK, va="center")

    ax_b.set_yticks(range(n_r))
    ax_b.set_yticklabels([r[1] for r in reversed(rows)], fontsize=9.2)
    ax_b.set_xlim(18, 56.5)
    ax_b.set_ylim(-0.55, n_r - 0.45)
    ax_b.set_xlabel("Correct out of 45 (*Holm p < 0.01)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.0, handletextpad=0.35, columnspacing=0.8)

    es.save_editorial_png(fig, out_path)


def main(out_dir: Path | None = None) -> None:
    target_dir = out_dir if out_dir is not None else (ROOT / "assets")
    live = json.loads((ROOT / "results" / "live_llm_benchmark.json").read_text(encoding="utf-8"))
    build_live_pareto_figure(live, target_dir / "live_llm_pareto_frontier.png")
    build_live_harm_figure(live, target_dir / "live_llm_verification_harm_audit.png")
    mf_path = ROOT / "results" / "fresh_holdout_multifamily" / "benchmark.json"
    if mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        build_fresh_holdout_figure(mf, target_dir / "fresh_holdout_multifamily_transfer.png")


if __name__ == "__main__":
    main()
