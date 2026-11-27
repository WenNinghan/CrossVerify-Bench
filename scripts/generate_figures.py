"""Render print-native WRM-style parametric Markov model figures (600 DPI, 194 mm) for CrossVerify-Bench."""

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
from crossverify.markov_theory import (
    MarkovVerifierChain,
    VerificationParams,
    compute_phase_diagram_grid,
)


def build_phase_diagram(out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.175, 0.365, 0.695])
    ax_b = fig.add_axes([0.585, 0.175, 0.385, 0.695])

    alphas = np.linspace(0.0, 0.45, 90)
    betas = np.linspace(0.0, 0.55, 90)
    AA, BB, dp = compute_phase_diagram_grid(0.80, 0.60, 0.35, alphas, betas, T=1)

    ax_a.contourf(AA, BB, dp * 100.0, levels=np.linspace(-14, 12, 14), cmap=es.get_diverge_cmap())
    ax_a.contour(AA, BB, dp * 100.0, levels=[0.0], colors=[es.INK], linewidths=1.5, linestyles="--")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(es.SPINE)
    ax_a.spines["bottom"].set_color(es.SPINE)
    es.add_panel_header(ax_a, "a", r"Single-round gain $\Delta p_1$ ($p_0 = 0.80$)", x_title=0.11, y=1.035)
    ax_a.text(0.04, 0.08, "Net gain\n(> 0 pp)", fontsize=9.2, color=es.INK)
    ax_a.text(0.25, 0.41, "Net loss\n(< 0 pp)", fontsize=9.2, color="white")
    ax_a.set_xlabel(r"False-rejection rate $\alpha$")
    ax_a.set_ylabel(r"False-acceptance rate $\beta$")

    # (b) Multi-round recurrences: early stop vs unconditional re-review
    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", "Multi-round stopping rules", x_title=0.11, y=1.035)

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


def build_sim_pareto(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 84.0 * es.MM))
    ax_a = fig.add_axes([0.075, 0.175, 0.385, 0.695])
    ax_b = fig.add_axes([0.645, 0.175, 0.325, 0.695])

    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Parametric simulation trade-offs", x_title=0.10, y=1.035)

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
    ax_a.set_ylim(50, 97)
    ax_a.legend(loc="lower right", fontsize=9.0, handletextpad=0.35)

    # (b) Analytical vs Monte-Carlo residual check
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", "Formula vs. simulation residual", x_title=0.11, y=1.035)

    s3_cfgs = [c for c in cfgs if c["topology_family"] == "S3_GenVerifyLoop"][:6]
    labels = [c["config_id"].replace("S3_", "").replace("_", " ")[:18] for c in s3_cfgs]
    accs = [c["accuracy"] * 100.0 for c in s3_cfgs]
    stds = [c["accuracy_std"] * 100.0 for c in s3_cfgs]
    yi = np.arange(len(s3_cfgs))
    for i in range(len(s3_cfgs)):
        if i % 2 == 1:
            ax_b.axhspan(i - 0.42, i + 0.42, color=es.ROW_STRIPE, zorder=0)
    ax_b.errorbar(accs, yi, xerr=stds, fmt="o", color=es.C_BLUE, markersize=4.8, lw=1.2, capsize=2.8)
    ax_b.set_yticks(yi)
    ax_b.set_yticklabels(labels, fontsize=9.0)
    ax_b.set_xlabel("Accuracy across 100 seeds (% ± SD)")

    es.save_editorial_png(fig, out_path)


def build_sim_difficulty(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 80.0 * es.MM))
    ax = fig.add_axes([0.225, 0.185, 0.745, 0.680])
    es.style_panel_horizontal(ax)
    es.add_panel_header(ax, "a", "Simulated accuracy across difficulty strata (100 seeds)", x_title=0.055, y=1.035)

    cmap_cfg = {c["config_id"]: c for c in sim["configurations"]}
    sel = [
        ("S5_Router_Strict", "Router-Strict"),
        ("S5_Router_Balanced", "Router-Balanced"),
        ("S5_Router_Eco", "Router-Eco"),
        ("S4_Debate_Frontier", "Debate (Frontier)"),
        ("S3_Frontier_ToolVer_R2", "GenVerify (Tool)"),
        ("S1_Frontier", "SinglePass (70B)"),
    ]
    sel = [(k, v) for k, v in sel if k in cmap_cfg]
    yi = np.arange(len(sel))
    h = 0.24
    for i in range(len(sel)):
        bg = es.HERO_WASH if i == 0 else (es.ROW_STRIPE if i % 2 == 1 else "white")
        ax.axhspan(i - 0.44, i + 0.44, color=bg, zorder=0)

    ax.barh(yi + h, [cmap_cfg[k]["easy_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_TEAL, label="Easy")
    ax.barh(yi, [cmap_cfg[k]["medium_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_BLUE, label="Medium")
    ax.barh(yi - h, [cmap_cfg[k]["hard_accuracy"] * 100 for k, _ in reversed(sel)], height=h, color=es.C_BURGUNDY, label="Hard")
    ax.set_yticks(yi)
    ax.set_yticklabels([v for _, v in reversed(sel)], fontsize=9.2)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Simulated accuracy (%)")
    ax.legend(loc="lower right", ncol=3, fontsize=9.0, columnspacing=0.8)

    es.save_editorial_png(fig, out_path)


def build_sim_routing_latency(sim: dict, out_path: Path) -> None:
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 82.0 * es.MM))
    ax_a = fig.add_axes([0.165, 0.185, 0.335, 0.675])
    ax_b = fig.add_axes([0.585, 0.185, 0.385, 0.675])

    es.style_panel_horizontal(ax_a)
    es.add_panel_header(ax_a, "a", "Router tier shares", x_title=0.14, y=1.035)
    routers = [c for c in sim["configurations"] if c["topology_family"] == "S5_ParetoAdaptiveRouter"]
    yi = np.arange(len(routers))
    r_lbls = [c["config_id"].replace("S5_Router_", "") for c in routers]
    t1 = [c["metadata"]["router_tier_allocation"].get("tier1_fast", 0.0) * 100 for c in routers]
    t2 = [c["metadata"]["router_tier_allocation"].get("tier2_verify", 0.0) * 100 for c in routers]
    t3 = [100.0 - a - b for a, b in zip(t1, t2)]
    ax_a.barh(yi, t1, height=0.52, color=es.C_TEAL, label="Fast")
    ax_a.barh(yi, t2, left=t1, height=0.52, color=es.C_BLUE, label="Verify")
    ax_a.barh(yi, t3, left=np.add(t1, t2), height=0.52, color=es.C_BURGUNDY, label="Debate")
    ax_a.set_yticks(yi)
    ax_a.set_yticklabels(r_lbls, fontsize=9.2)
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Task share (%)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=9.0, columnspacing=0.6, handlelength=1.0)

    es.style_panel_tinted(ax_b)
    es.add_panel_header(ax_b, "b", "P95 latency vs. accuracy", x_title=0.11, y=1.035)
    for c in sim["configurations"]:
        col = es.C_BURGUNDY if c["topology_family"] == "S5_ParetoAdaptiveRouter" else es.C_SLATE
        mk = "P" if c["topology_family"] == "S5_ParetoAdaptiveRouter" else "o"
        ax_b.scatter([c["p95_latency_ms"] / 1000.0], [c["accuracy"] * 100.0], s=38, color=col, marker=mk, alpha=0.85)
    ax_b.set_xlabel("Simulated P95 critical-path latency (s)")
    ax_b.set_ylabel("Simulated accuracy (%)")

    es.save_editorial_png(fig, out_path)


def main() -> None:
    sim = json.loads((ROOT / "results" / "crossverify_pareto_benchmark.json").read_text(encoding="utf-8"))
    build_phase_diagram(ROOT / "assets" / "verifier_phase_diagram.png")
    build_sim_pareto(sim, ROOT / "assets" / "pareto_frontier_cost_vs_accuracy.png")
    build_sim_difficulty(sim, ROOT / "assets" / "difficulty_stratified_breakdown.png")
    build_sim_routing_latency(sim, ROOT / "assets" / "routing_allocation_and_latency.png")


if __name__ == "__main__":
    main()
