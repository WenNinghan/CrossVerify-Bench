"""Render print-native WRM-style parametric Markov model figures (600 DPI, 194 mm) for CrossVerify-Bench."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossverify import editorial_style as es
from crossverify.markov_theory import (
    MarkovVerifierChain,
    VerificationParams,
    compute_phase_diagram_grid,
)


def build_phase_diagram(out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.175, 0.345, 0.695])
    cax = fig.add_axes([0.432, 0.175, 0.014, 0.695])
    ax_b = fig.add_axes([0.595, 0.175, 0.375, 0.695])

    alphas = np.linspace(0.0, 0.45, 90)
    betas = np.linspace(0.0, 0.55, 90)
    AA, BB, dp = compute_phase_diagram_grid(0.80, 0.60, 0.35, alphas, betas, T=1)
    dp_pp = dp * 100.0

    # Zero-centered diverging norm: burgundy = net loss (<0 pp), white = 0 pp, teal = net gain (>0 pp)
    vmin = float(np.floor(np.min(dp_pp)))
    vmax = float(np.ceil(np.max(dp_pp)))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    levels = np.unique(np.concatenate([np.linspace(vmin, 0.0, 8), np.linspace(0.0, vmax, 8)]))
    cf = ax_a.contourf(AA, BB, dp_pp, levels=levels, cmap=es.get_loss_gain_cmap(), norm=norm)
    ax_a.contour(AA, BB, dp_pp, levels=[0.0], colors=[es.INK], linewidths=1.5, linestyles="--")

    cb = fig.colorbar(cf, cax=cax)
    cb.set_label(r"$\Delta p_1$ (pp)", fontsize=9.2, color=es.INK)
    cb.ax.tick_params(labelsize=9.0, colors=es.INK, length=2.5, width=0.7)
    cb.set_ticks([-8, -4, 0, 4, 8, 12])
    for sp in cb.ax.spines.values():
        sp.set_edgecolor(es.SPINE)
        sp.set_linewidth(0.75)

    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(es.SPINE)
    ax_a.spines["bottom"].set_color(es.SPINE)
    es.add_panel_header(ax_a, "a", r"Single-round gain $\Delta p_1$ ($p_0 = 0.80$)", x_title=0.115, y=1.035)
    ax_a.text(0.025, 0.075, "Net gain\n(> 0 pp)", fontsize=9.2, color=es.INK)
    ax_a.text(0.295, 0.415, "Net loss\n(< 0 pp)", fontsize=9.2, color=es.INK)
    ax_a.set_xlabel(r"False-rejection rate $\alpha$")
    ax_a.set_ylabel(r"False-acceptance rate $\beta$")

    # (b) Multi-round recurrences: early stop vs unconditional re-review
    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", "Multi-round stopping rules", x_title=0.115, y=1.035)

    steps = np.arange(0, 6)
    harm_ch = MarkovVerifierChain(VerificationParams(p0=0.80, alpha=0.28, beta=0.35, q_i2c=0.50, q_c2i=0.38))
    good_ch = MarkovVerifierChain(VerificationParams(p0=0.80, alpha=0.05, beta=0.15, q_i2c=0.68, q_c2i=0.12))

    ax_b.plot(steps, [good_ch.accuracy_at_step(int(t), True) * 100 for t in steps], "-o",
              color=es.C_TEAL, lw=1.9, markersize=4.8, label=r"Low-$\alpha$ (early stop)")
    ax_b.plot(steps, [harm_ch.accuracy_at_step(int(t), True) * 100 for t in steps], "--s",
              color=es.C_BRONZE, lw=1.8, markersize=4.8, label=r"High-$\alpha$ (early stop)")
    ax_b.plot(steps, [harm_ch.accuracy_at_step(int(t), False) * 100 for t in steps], "-^",
              color=es.C_BURGUNDY, lw=1.9, markersize=4.8, label=r"High-$\alpha$ (re-review)")
    ax_b.axhline(80.0, color=es.REF_LINE, ls=":", lw=0.9)

    ax_b.set_xticks(steps)
    ax_b.set_ylim(58, 96)
    ax_b.set_xlabel("Review-repair rounds T")
    ax_b.set_ylabel("Expected accuracy (%)")
    ax_b.legend(loc="lower left", fontsize=9.0, handlelength=1.4)

    es.save_editorial_png(fig, out_path)


_S3_SHORT_LABELS = {
    "S3_GV1_Frontier_WeakVer": "GV1 Front. + Weak",
    "S3_GV3_Frontier_WeakVer_Homog": "GV3-H Front. + Weak",
    "S3_GV1_Fast_MidVer": "GV1 Fast + Mid",
    "S3_GV2_Mid_MidVer": "GV2 Mid + Mid",
    "S3_GV1_Mid_CalibVer": "GV1 Mid + Calib",
    "S3_GV2_Mid_CalibVer": "GV2 Mid + Calib",
    "S3_GV2_Frontier_CalibVer": "GV2 Front. + Calib",
    "S3_GV1_Frontier_ToolVer": "GV1 Front. + Tool",
    "S3_GV3_Frontier_ToolVer": "GV3 Front. + Tool",
}


def build_sim_pareto(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 90.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.165, 0.385, 0.705])
    ax_b = fig.add_axes([0.665, 0.165, 0.305, 0.705])

    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Parametric simulation trade-offs", x_title=0.105, y=1.035)

    fam_map = {
        "S1_SinglePass": (es.C_SLATE, "o", "Single-pass"),
        "S2_SelfConsistency": (es.C_BRONZE, "s", "Self-consistency"),
        "S3_GenVerifyLoop": (es.C_BLUE, "^", "Review-repair"),
        "S4_AdversarialDebateDAG": (es.C_PLUM, "D", "Debate"),
        "S5_ParetoAdaptiveRouter": (es.C_BURGUNDY, "P", "Router"),
    }
    seen = set()
    cfgs = sim["configurations"]
    for c in cfgs:
        tf = c["topology_family"]
        col, mk, lbl = fam_map[tf]
        ax_a.scatter([c["mean_tokens"]], [c["accuracy"] * 100.0], s=36, color=col, marker=mk,
                     label=(lbl if tf not in seen else None), alpha=0.88, zorder=5)
        seen.add(tf)

    front = sorted([c for c in cfgs if c["is_pareto_2d"]], key=lambda x: x["mean_tokens"])
    ax_a.plot([c["mean_tokens"] for c in front], [c["accuracy"] * 100.0 for c in front], color=es.C_TEAL, lw=1.8, zorder=4)
    ax_a.set_xlabel("Simulated mean tokens")
    ax_a.set_ylabel("Simulated accuracy (%)")
    ax_a.set_ylim(50, 100.5)
    ax_a.legend(loc="lower right", fontsize=9.0, handletextpad=0.35)

    # (b) Analytical vs simulation residuals from markov_validation["s3_benchmark_validation"]
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Markov formula residuals", x_title=0.13, y=1.035)

    s3_val = sim["markov_validation"]["s3_benchmark_validation"]
    if not s3_val:
        raise ValueError("Missing markov_validation['s3_benchmark_validation'] records.")

    n_s3 = len(s3_val)
    yi = np.arange(n_s3)
    labels = []
    resids_pp = []
    for rec in reversed(s3_val):
        cid = rec["config_id"]
        labels.append(_S3_SHORT_LABELS.get(cid, cid.replace("S3_", "").replace("_", " ")))
        resids_pp.append((rec["empirical_accuracy"] - rec["analytical_accuracy"]) * 100.0)

    for i in range(n_s3):
        if i % 2 == 1:
            ax_b.axhspan(i - 0.42, i + 0.42, color=es.ROW_STRIPE, zorder=0)

    ax_b.axvspan(-0.5, 0.5, color=es.TEAL_WASH, alpha=0.55, zorder=1)
    ax_b.axvline(0.0, color=es.INK, lw=0.95, ls="-", zorder=2)
    ax_b.axvline(-0.5, color=es.REF_LINE, lw=0.75, ls="--", zorder=2)
    ax_b.axvline(0.5, color=es.REF_LINE, lw=0.75, ls="--", zorder=2)
    for y_pos, r_pp in zip(yi, resids_pp):
        col = es.C_TEAL if abs(r_pp) <= 0.5 else es.C_BURGUNDY
        ax_b.plot([0.0, r_pp], [y_pos, y_pos], color=col, lw=1.6, zorder=3)
        ax_b.scatter([r_pp], [y_pos], s=36, color=col, zorder=4)

    max_lim = max(0.62, max(abs(x) for x in resids_pp) + 0.12)
    ax_b.set_xlim(-max_lim, max_lim)
    ax_b.set_xticks([-0.5, 0.0, 0.5])
    ax_b.set_yticks(yi)
    ax_b.set_yticklabels(labels, fontsize=9.0)
    ax_b.set_ylim(-0.55, n_s3 - 0.45)
    ax_b.set_xlabel("Empirical minus analytical (pp)")

    es.save_editorial_png(fig, out_path)


def build_sim_difficulty(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 88.0 * es.MM))
    ax = fig.add_axes([0.240, 0.155, 0.730, 0.650])
    es.style_panel_horizontal(ax)
    es.add_panel_header(ax, "a", "Simulated accuracy across difficulty strata (100 seeds)", x_title=0.055, y=1.135)

    cmap_cfg = {c["config_id"]: c for c in sim["configurations"]}
    sel = [
        ("S5_Router_Strict", "Router-Strict"),
        ("S5_Router_Balanced", "Router-Balanced"),
        ("S5_Router_Eco", "Router-Eco"),
        ("S4_Debate_Hetero_ToolJudge", "Debate (ToolJudge)"),
        ("S3_GV3_Frontier_ToolVer", "GenVerify@3 (Tool)"),
        ("S1_Frontier", "SinglePass (70B)"),
    ]
    for cfg_id, _ in sel:
        if cfg_id not in cmap_cfg:
            raise KeyError(f"Requested config_id {cfg_id!r} missing from simulation benchmark JSON.")

    n_s = len(sel)
    yi = np.arange(n_s)
    h = 0.24
    for idx in range(n_s):
        yp = n_s - 1 - idx
        bg = es.HERO_WASH if idx == 0 else (es.ROW_STRIPE if idx % 2 == 1 else "white")
        ax.axhspan(yp - 0.44, yp + 0.44, color=bg, zorder=0)

    ax.barh(yi + h, [cmap_cfg[k]["easy_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_TEAL, label="Easy")
    ax.barh(yi, [cmap_cfg[k]["medium_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_BLUE, label="Medium")
    ax.barh(yi - h, [cmap_cfg[k]["hard_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_BURGUNDY, label="Hard")
    ax.set_yticks(yi)
    ax.set_yticklabels([v for _, v in reversed(sel)], fontsize=9.2)
    ax.set_xlim(0, 105)
    ax.set_ylim(-0.55, n_s - 0.45)
    ax.set_xlabel("Simulated accuracy (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, columnspacing=1.0, handlelength=1.1)

    es.save_editorial_png(fig, out_path)


def build_sim_routing_latency(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 86.0 * es.MM))
    ax_a = fig.add_axes([0.130, 0.165, 0.355, 0.625])
    ax_b = fig.add_axes([0.585, 0.165, 0.385, 0.625])

    es.style_panel_horizontal(ax_a)
    es.add_panel_header(ax_a, "a", "Router tier shares", x_title=0.14, y=1.145)
    routers = [c for c in sim["configurations"] if c["topology_family"] == "S5_ParetoAdaptiveRouter"]
    if not routers:
        raise ValueError("No S5_ParetoAdaptiveRouter configurations found in benchmark JSON.")

    strata = ("easy", "medium", "hard")
    t1, t2, t3 = [], [], []
    for c in routers:
        alloc = c["metadata"]["router_tier_allocation"]
        for d in strata:
            if d not in alloc:
                raise KeyError(f"Missing stratum {d!r} in router_tier_allocation for {c['config_id']}.")
        # Equal-weighted average across the 3 balanced difficulty strata (60 tasks each)
        v1 = float(np.mean([alloc[d]["tier1_fast"] for d in strata])) * 100.0
        v2 = float(np.mean([alloc[d]["tier2_verified"] for d in strata])) * 100.0
        v3 = float(np.mean([alloc[d]["tier3_hetero_debate"] for d in strata])) * 100.0
        assert abs((v1 + v2 + v3) - 100.0) < 1e-6, (
            f"Tier shares violate conservation for {c['config_id']}: {v1:.4f}+{v2:.4f}+{v3:.4f}"
        )
        t1.append(v1)
        t2.append(v2)
        t3.append(v3)

    yi = np.arange(len(routers))
    r_lbls = [c["config_id"].replace("S5_Router_", "") for c in routers]
    ax_a.barh(yi, t1, height=0.54, color=es.C_TEAL, label="Fast")
    ax_a.barh(yi, t2, left=t1, height=0.54, color=es.C_BLUE, label="Verify")
    ax_a.barh(yi, t3, left=np.add(t1, t2), height=0.54, color=es.C_BURGUNDY, label="Debate")
    ax_a.set_yticks(yi)
    ax_a.set_yticklabels(r_lbls, fontsize=9.2)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.55, len(routers) - 0.45)
    ax_a.set_xlabel("Task share (%)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.0, columnspacing=0.65, handlelength=1.0)

    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", "P95 latency vs. accuracy", x_title=0.115, y=1.145)
    seen_router = False
    seen_static = False
    for c in sim["configurations"]:
        is_r = c["topology_family"] == "S5_ParetoAdaptiveRouter"
        col = es.C_BURGUNDY if is_r else es.C_SLATE
        mk = "P" if is_r else "o"
        lbl = None
        if is_r and not seen_router:
            lbl = "Router (S5)"
            seen_router = True
        elif (not is_r) and not seen_static:
            lbl = "Static (S1-S4)"
            seen_static = True
        ax_b.scatter([c["p95_latency_ms"] / 1000.0], [c["accuracy"] * 100.0], s=40, color=col, marker=mk, alpha=0.88, label=lbl, zorder=5 if is_r else 4)
    ax_b.set_ylim(50, 100.5)
    ax_b.set_xlabel("Simulated P95 critical-path latency (s)")
    ax_b.set_ylabel("Simulated accuracy (%)")
    ax_b.legend(loc="lower right", fontsize=9.0, handletextpad=0.35)

    es.save_editorial_png(fig, out_path)


def main(out_dir: Path | None = None) -> None:
    sim = json.loads((ROOT / "results" / "crossverify_pareto_benchmark.json").read_text(encoding="utf-8"))
    target_dir = out_dir if out_dir is not None else (ROOT / "assets")
    build_phase_diagram(target_dir / "verifier_phase_diagram.png")
    build_sim_pareto(sim, target_dir / "pareto_frontier_cost_vs_accuracy.png")
    build_sim_difficulty(sim, target_dir / "difficulty_stratified_breakdown.png")
    build_sim_routing_latency(sim, target_dir / "routing_allocation_and_latency.png")


if __name__ == "__main__":
    main()
