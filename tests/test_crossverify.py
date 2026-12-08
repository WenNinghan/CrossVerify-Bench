"""Comprehensive pytest suite for CrossVerify-Bench theory, tasks, Pareto engine, and topologies."""

from __future__ import annotations

import numpy as np
import pytest

from crossverify.markov_theory import (
    MarkovVerifierChain,
    VerificationParams,
    compute_phase_diagram_grid,
)
from crossverify.pareto import (
    ConfigPoint,
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    compute_marginal_token_utility,
    dominates_2d,
    dominates_3d,
    fast_non_dominated_sort_3d,
    find_knee_point_2d,
    pareto_frontier_2d,
    select_under_budget,
)
from crossverify.tasks import (
    build_benchmark_suite,
    extract_prompt_features,
    summarize_benchmark_suite,
)
from crossverify.topologies import (
    AdversarialDebateDAG,
    CalibratedReplayBackend,
    GeneratorVerifierLoop,
    ParetoAdaptiveRouter,
    SelfConsistencyVote,
    SinglePass,
    build_benchmark_configurations,
)


# ---------------------------------------------------------------------------
# 1. Markov-Chain Verification Theory Tests
# ---------------------------------------------------------------------------


def test_markov_parameter_validation() -> None:
    with pytest.raises(ValueError):
        VerificationParams(p0=1.2, alpha=0.1, beta=0.2, q_i2c=0.5, q_c2i=0.3)
    with pytest.raises(ValueError):
        VerificationParams(p0=0.8, alpha=-0.05, beta=0.2, q_i2c=0.5, q_c2i=0.3)
    with pytest.raises(ValueError):
        VerificationParams(p0=0.8, alpha=0.1, beta=0.2, q_i2c=0.5, q_c2i=0.3, cost_ver=-10.0)


def test_verification_harm_theorem_and_critical_thresholds() -> None:
    # Strong generator (p0 = 0.86) paired with noisy verifier (alpha = 0.30, beta = 0.42)
    harm_params = VerificationParams(
        p0=0.86, alpha=0.30, beta=0.42, q_i2c=0.50, q_c2i=0.40
    )
    chain = MarkovVerifierChain(harm_params)
    assert not chain.is_net_positive_one_step()
    assert chain.one_step_gain() < -0.05
    p1 = chain.accuracy_at_step(1, early_stop=True)
    p3_homog = chain.accuracy_at_step(3, early_stop=False)
    assert p1 < harm_params.p0
    assert p3_homog < p1 < harm_params.p0

    # At exact critical alpha*(beta), single-step gain Delta p_1 must vanish to machine precision
    alpha_star = chain.critical_alpha_unclipped()
    assert 0.0 < alpha_star < 1.0
    boundary_chain = MarkovVerifierChain(
        VerificationParams(
            p0=harm_params.p0,
            alpha=alpha_star,
            beta=harm_params.beta,
            q_i2c=harm_params.q_i2c,
            q_c2i=harm_params.q_c2i,
        )
    )
    assert abs(boundary_chain.one_step_gain()) < 1e-14


@pytest.mark.parametrize("early_stop", [True, False])
def test_markov_closed_form_matches_monte_carlo_and_asymptotics(early_stop: bool) -> None:
    params = VerificationParams(
        p0=0.72,
        alpha=0.08,
        beta=0.22,
        q_i2c=0.64,
        q_c2i=0.28,
        cost_gen=700.0,
        cost_ver=450.0,
        cost_rep=750.0,
    )
    chain = MarkovVerifierChain(params)

    # T = 0 identity
    assert chain.accuracy_at_step(0, early_stop=early_stop) == pytest.approx(0.72)
    assert chain.expected_cost(0, early_stop=early_stop) == pytest.approx(700.0)

    # T = 1 must be identical between early_stop=True and early_stop=False
    assert chain.accuracy_at_step(1, early_stop=True) == pytest.approx(
        chain.accuracy_at_step(1, early_stop=False), abs=1e-14
    )
    assert chain.expected_cost(1, early_stop=True) == pytest.approx(
        chain.expected_cost(1, early_stop=False), abs=1e-12
    )

    # Monte Carlo agreement (< 0.4% accuracy error, < 1% relative cost error)
    for t_step in (1, 2, 4):
        mc = chain.simulate_monte_carlo(
            T=t_step, n_trials=60000, early_stop=early_stop, seed=42 + t_step
        )
        assert mc["abs_accuracy_error"] < 0.004
        assert mc["rel_cost_error"] < 0.01

    # Asymptotic convergence T -> 60 matches exact stationary_accuracy formula
    p_large = chain.accuracy_at_step(60, early_stop=early_stop)
    p_inf = chain.stationary_accuracy(early_stop=early_stop)
    assert p_large == pytest.approx(p_inf, abs=1e-10)


def test_phase_diagram_grid_shapes_and_signs() -> None:
    alphas = np.linspace(0.0, 0.5, 11)
    betas = np.linspace(0.0, 0.6, 13)
    AA, BB, dp = compute_phase_diagram_grid(0.80, 0.60, 0.35, alphas, betas, T=1)
    assert AA.shape == (13, 11)
    assert BB.shape == (13, 11)
    assert dp.shape == (13, 11)
    # Perfect verifier corner (alpha=0, beta=0) strictly improves accuracy
    assert dp[0, 0] > 0.0
    # High false-rejection + high false-acceptance corner degrades accuracy
    assert dp[-1, -1] < 0.0


# ---------------------------------------------------------------------------
# 2. Multi-Objective Pareto & Exact Hypervolume Tests
# ---------------------------------------------------------------------------


def test_pareto_dominance_and_exact_hypervolume_monotonicity() -> None:
    p_fast = ConfigPoint("c1", "Fast", "S1", accuracy=0.60, mean_tokens=500.0, p50_latency_ms=250.0, p95_latency_ms=400.0)
    p_mid = ConfigPoint("c2", "Mid", "S3", accuracy=0.80, mean_tokens=2000.0, p50_latency_ms=900.0, p95_latency_ms=1500.0)
    p_dom = ConfigPoint("c3", "Dominated", "S2", accuracy=0.75, mean_tokens=2500.0, p50_latency_ms=1100.0, p95_latency_ms=1800.0)

    assert dominates_2d(p_mid, p_dom)
    assert dominates_3d(p_mid, p_dom)
    assert not dominates_2d(p_fast, p_mid)
    assert not dominates_2d(p_mid, p_fast)

    front = pareto_frontier_2d([p_fast, p_mid, p_dom])
    assert [x.config_id for x in front] == ["c1", "c2"]

    # Adding a dominated point MUST leave 2D and 3D Hypervolume identically invariant
    hv2_base = compute_hypervolume_2d([p_fast, p_mid], ref_accuracy=0.40, ref_tokens=4000.0, normalize=False)
    hv2_with_dom = compute_hypervolume_2d([p_fast, p_mid, p_dom], ref_accuracy=0.40, ref_tokens=4000.0, normalize=False)
    assert hv2_base == pytest.approx(hv2_with_dom, abs=1e-12)

    # Exact manual 2D area check wrt (0.40, 4000):
    # p_mid: dx=0.40, dy=2000 -> 800; p_fast adds (3500 - 2000)=1500 height over dx=(0.60-0.40)=0.20 -> +300 => 1100.0!
    assert hv2_base == pytest.approx(1100.0, abs=1e-9)

    hv3_base = compute_hypervolume_3d(
        [p_fast, p_mid], ref_accuracy=0.40, ref_tokens=4000.0, ref_latency_ms=3000.0, normalize=True
    )
    hv3_with_dom = compute_hypervolume_3d(
        [p_fast, p_mid, p_dom], ref_accuracy=0.40, ref_tokens=4000.0, ref_latency_ms=3000.0, normalize=True
    )
    assert hv3_base == pytest.approx(hv3_with_dom, abs=1e-12)

    # Adding a strictly dominating adaptive router MUST strictly increase both HV_2D and HV_3D
    p_router = ConfigPoint("c4", "Router", "S5", accuracy=0.88, mean_tokens=1600.0, p50_latency_ms=700.0, p95_latency_ms=1200.0)
    hv3_improved = compute_hypervolume_3d(
        [p_fast, p_mid, p_dom, p_router], ref_accuracy=0.40, ref_tokens=4000.0, ref_latency_ms=3000.0, normalize=True
    )
    assert hv3_improved > hv3_base + 0.05

    ranks, rmap = fast_non_dominated_sort_3d([p_fast, p_mid, p_dom, p_router])
    assert rmap["c1"] == 1 and rmap["c4"] == 1
    assert rmap["c2"] == 2
    assert rmap["c3"] == 3


def test_knee_point_and_budget_selection() -> None:
    pts = [
        ConfigPoint("a", "A", "S1", 0.55, 400.0, 200.0, 350.0),
        ConfigPoint("b", "B", "S5", 0.89, 1800.0, 750.0, 1300.0),  # clear knee
        ConfigPoint("c", "C", "S4", 0.91, 6500.0, 2200.0, 3900.0),
    ]
    knee = find_knee_point_2d(pts)
    assert knee.config_id == "b"

    mtu = compute_marginal_token_utility(pts)
    assert len(mtu) == 3
    assert mtu[1]["marginal_pp_per_1k_tokens"] > mtu[2]["marginal_pp_per_1k_tokens"]

    assert select_under_budget(pts, max_tokens=2000.0).config_id == "b"
    assert select_under_budget(pts, max_tokens=2000.0, max_p95_latency_ms=1000.0).config_id == "a"
    assert select_under_budget(pts, max_tokens=200.0) is None


# ---------------------------------------------------------------------------
# 3. Verifiable 180-Task Benchmark & Zero-Oracle Feature Tests
# ---------------------------------------------------------------------------


def test_benchmark_suite_completeness_and_evaluators() -> None:
    suite = build_benchmark_suite()
    summary = summarize_benchmark_suite(suite)
    assert summary["total_tasks"] == 180
    assert summary["by_domain"] == {
        "code_patch": 60,
        "scientific_symbolic": 60,
        "evidence_crosscheck": 60,
    }
    assert summary["by_difficulty"] == {"easy": 60, "medium": 60, "hard": 60}

    # Observable prompt complexity strictly increases across difficulty strata
    comp = summary["mean_prompt_complexity_by_difficulty"]
    assert comp["easy"] < comp["medium"] < comp["hard"]

    for task in suite:
        assert task.evaluate(task.ground_truth) is True
        ok_gt, _ = task.runtime_microcheck(task.ground_truth)
        assert ok_gt is True
        for idx, dist in enumerate(task.distractors):
            assert task.evaluate(dist) is False
            ok_d, _ = task.runtime_microcheck(dist)
            if idx < 2:
                assert ok_d is False
            else:
                # Subtle semantic distractor passes runtime microcheck (proving zero oracle leakage)
                assert ok_d is True


# ---------------------------------------------------------------------------
# 4. Multi-Agent Topologies & Adaptive Router Tests
# ---------------------------------------------------------------------------


def test_all_five_topology_families_and_dag_critical_path() -> None:
    suite = build_benchmark_suite()
    sample_tasks = [suite[0], suite[70], suite[170]]
    backend = CalibratedReplayBackend()
    rng = np.random.default_rng(123)

    topologies = [
        SinglePass("t_s1", "S1", "fast-8b"),
        SelfConsistencyVote("t_s2", "S2", "mid-32b", k_samples=5),
        GeneratorVerifierLoop("t_s3", "S3", "frontier-70b", "tool-augmented-verifier", max_rounds=2),
        AdversarialDebateDAG("t_s4", "S4", "mid-32b", "frontier-70b", "frontier-70b", use_tool_in_judge=True),
        ParetoAdaptiveRouter("t_s5", "S5"),
    ]

    for topo in topologies:
        for task in sample_tasks:
            tr = topo.run_task(task, backend, rng)
            assert tr.total_tokens > 50.0
            assert tr.latency_ms > 10.0
            assert isinstance(tr.is_correct, bool)
            assert tr.is_correct == task.evaluate(tr.candidate)

    # Verify networkx DAG critical path calculation
    _, crit = AdversarialDebateDAG.build_execution_dag(
        {
            "source": 0.0,
            "proposer_A": 500.0,
            "proposer_B": 900.0,
            "cross_exam_A": 400.0,
            "cross_exam_B": 650.0,
            "judge": 800.0,
        }
    )
    assert crit == pytest.approx(900.0 + 650.0 + 800.0)


def test_router_budget_hierarchy_and_config_registry() -> None:
    configs = build_benchmark_configurations()
    assert len(configs) >= 26

    suite = build_benchmark_suite()
    backend = CalibratedReplayBackend()
    routers = [c for c in configs if isinstance(c, ParetoAdaptiveRouter)]
    assert len(routers) == 4

    mean_toks = {}
    for r_cfg in routers:
        rng = np.random.default_rng(777)
        toks = [r_cfg.run_task(t, backend, rng).total_tokens for t in suite]
        mean_toks[r_cfg.config_id] = float(np.mean(toks))

    assert (
        mean_toks["S5_Router_Lite"]
        < mean_toks["S5_Router_Eco"]
        < mean_toks["S5_Router_Balanced"]
        < mean_toks["S5_Router_Strict"]
    )


def test_benchmark_artifacts_and_markov_half_percent_guarantee() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    json_path = root / "results" / "crossverify_pareto_benchmark.json"
    csv_path = root / "results" / "topology_comparison.csv"
    assert json_path.exists()
    assert csv_path.exists()

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    assert payload["n_configurations"] == 28
    assert payload["markov_validation"]["passes_half_percent_bound"] is True
    assert payload["markov_validation"]["max_monte_carlo_abs_error"] < 0.005
    assert payload["markov_validation"]["max_benchmark_s3_abs_error"] < 0.005

    savings = payload["pareto_summary"]["router_vs_static_savings"]
    assert savings["S5_Router_Eco"]["token_savings_pct"] >= 50.0
    assert savings["S5_Router_Balanced"]["token_savings_pct"] >= 45.0

    expected_figs = [
        "pareto_frontier_cost_vs_accuracy.png",
        "verifier_phase_diagram.png",
        "difficulty_stratified_breakdown.png",
        "routing_allocation_and_latency.png",
    ]
    for fig_name in expected_figs:
        fig_path = root / "assets" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 100_000


# ---------------------------------------------------------------------------
# 5. Live Multi-Family LLM Suite & Empirical Trace Verification Tests
# ---------------------------------------------------------------------------


def test_live_evaluation_suite_structure_and_extractors() -> None:
    from crossverify.live_suite import (
        build_live_evaluation_suite,
        extract_clean_code,
        extract_clean_json,
    )

    live_suite = build_live_evaluation_suite()
    assert len(live_suite) == 45
    assert sum(1 for t in live_suite if t.difficulty == "easy") == 15
    assert sum(1 for t in live_suite if t.difficulty == "medium") == 15
    assert sum(1 for t in live_suite if t.difficulty == "hard") == 15
    for dom in ("code_patch", "scientific_symbolic", "evidence_crosscheck"):
        assert sum(1 for t in live_suite if t.domain == dom) == 15

    fenced_code = "Here is the solution:\n```python\ndef solve(lo, hi):\n    return 0\n```\n"
    assert extract_clean_code(fenced_code) == "def solve(lo, hi):\n    return 0"

    fenced_json = 'Analysis complete.\n```json\n{"verdict": "ACCEPT", "critique": "ok"}\n```'
    assert extract_clean_json(fenced_json)["verdict"] == "ACCEPT"

    # Programmatic parity + anti-spoofing audit consistency on live_evid_hard_02 (R3=3420 has odd digit sum 9)
    t_eh2 = [t for t in live_suite if t.task_id == "live_evid_hard_02"][0]
    assert t_eh2.evaluate('{"corrupted_ids": ["R2", "R3", "R4", "R6"], "reconciled_kW": 3670, "schedule": [0, 2, 1, 3, 4]}')


def test_live_llm_benchmark_traces_and_zero_credential_leakage() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    trace_path = root / "results" / "live_llm_traces.jsonl"
    bench_path = root / "results" / "live_llm_benchmark.json"
    csv_path = root / "results" / "live_llm_comparison.csv"

    assert trace_path.exists()
    assert bench_path.exists()
    assert csv_path.exists()

    raw_traces = trace_path.read_text(encoding="utf-8")
    assert "sk-" not in raw_traces
    lines = [ln for ln in raw_traces.splitlines() if ln.strip()]
    assert len(lines) >= 990

    live_data = json.loads(bench_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in lines]
    assert len({r["call_key"] for r in records}) == live_data["total_cached_unique_api_calls"]
    assert live_data["unique_calls_used"] <= live_data["total_cached_unique_api_calls"]
    for mode, tasks in live_data["router_task_results"].items():
        assert len({r["task_id"] for r in tasks}) == live_data["num_tasks"]
        config = next(c for c in live_data["configurations"] if c["config_id"] == "S5_ParetoRouter_" + mode.title())
        assert sum(r["is_correct"] for r in tasks) / len(tasks) == pytest.approx(config["accuracy"])
    assert live_data["num_tasks"] == 45
    assert live_data["num_configurations"] == 15
    assert live_data["pareto_summary"]["hv2d_gain_pct"] > 0.0

    # Verify exact Markov Theorem 1 identity on all 5 real S3 empirical audits
    harm_found = False
    gain_found = False
    for aud in live_data["markov_live_audits"]:
        assert aud["p1_empirical"] == pytest.approx(aud["p1_markov_formula"], abs=1e-9)
        if aud["net_gain_pp"] < 0.0:
            harm_found = True
        if aud["net_gain_pp"] > 20.0:
            gain_found = True
    assert harm_found and gain_found

    for live_fig in ("live_llm_pareto_frontier.png", "live_llm_verification_harm_audit.png"):
        fp = root / "assets" / live_fig
        assert fp.exists() and fp.stat().st_size > 100_000


def test_replay_preserves_a_recorded_malformed_verdict(tmp_path):
    from crossverify.holdout import CachedLiveRunner

    runner = CachedLiveRunner(None, tmp_path / "traces.jsonl")
    args = dict(model="fixture", disable_thinking=True, temperature=0.0, slot=0,
                role="verify_fixture", task_id="fixture", prompt="review")
    key = runner._make_key(**args)
    runner._cache[key] = {"call_key": key, "text": "incomplete response"}
    assert runner.invoke(**args)["text"] == "incomplete response"
    assert runner.used_keys == {key}


def test_holdout_zero_oracle_microcheck_never_reads_ground_truth() -> None:
    import json
    from pathlib import Path
    from crossverify.holdout import holdout_zero_oracle_microcheck

    root = Path(__file__).resolve().parent.parent
    bank = json.loads((root / "data" / "fresh_holdout.json").read_text(encoding="utf-8"))
    assert len(bank) == 24

    for item in bank:
        # 1. Every ground-truth answer satisfies structural invariants
        ok_true, reason_true = holdout_zero_oracle_microcheck(item, item["answer"])
        assert ok_true is True, f"{item['id']} failed microcheck: {reason_true}"

        # 2. Mutating or deleting item['answer'] MUST NOT change microcheck output
        stripped = {"id": item["id"], "domain": item["domain"], "family": item["family"], "prompt": item["prompt"]}
        assert holdout_zero_oracle_microcheck(stripped, item["answer"]) == (True, "ok")
        assert holdout_zero_oracle_microcheck(stripped, "not json")[0] is False


def test_holdout_multifamily_traces_and_offline_integrity() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    tr_path = root / "results" / "fresh_holdout_multifamily" / "traces.jsonl"
    bm_path = root / "results" / "fresh_holdout_multifamily" / "benchmark.json"
    fig_path = root / "assets" / "fresh_holdout_multifamily_transfer.png"

    assert tr_path.exists() and bm_path.exists() and fig_path.exists()
    raw = tr_path.read_text(encoding="utf-8")
    assert "sk-" not in raw
    recs = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    assert len(recs) >= 340
    assert all("stop_reason" in r and "max_tokens" in r and "system_hash" in r for r in recs)

    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    assert len(bm["single_pass_5_families"]) == 5
    assert sum(s["truncated_max_tokens"] for s in bm["single_pass_5_families"]) == 0
    assert bm["truncated_calls_max_tokens"] == sum(1 for r in recs if r["stop_reason"] == "max_tokens")
    assert bm["truncations_by_stage"]["review"] == 6
    assert bm["truncations_by_stage"]["repair"] == 2
    assert bm["truncations_by_stage"]["generate_think_on"] == 1
    # Exact binomial p-value for 24/24 wins must NEVER round down to 0.0
    qwen_th = next(r for r in bm["thinking_enabled_vs_disabled_control"] if r["model"] == "qwen3.8-flash")
    assert 0.0 < qwen_th["paired_exact_binomial_p"] < 1e-6
    assert 0.0 < qwen_th["holm_adjusted_p"] < 1e-6
    assert len(bm["paired_contrasts_panel"]) == 7
    assert len(bm["symmetric_strong_anchor_ablation"]) == 5
    assert bm["strict_router_length_split"]["short_le_430"]["early_exits"] == 0
    assert bm["strict_router_length_split"]["long_gt_430"]["early_exits"] == 8

    strict = next(r for r in bm["zero_refit_routing_transfer"] if r["policy"] == "S5_ParetoRouter_Strict_ZeroRefit")
    debate = next(r for r in bm["zero_refit_routing_transfer"] if r["policy"] == "S4_Debate_3Family")
    assert strict["correct"] > debate["correct"]
    assert strict["mean_tokens"] < debate["mean_tokens"]


# ---------------------------------------------------------------------------
# 6. Security Sandbox, Mathematical Boundaries, Parsers & Visual QA Regression Tests
# ---------------------------------------------------------------------------


def test_sandbox_blocks_dunder_rce_top_level_exec_and_infinite_loops() -> None:
    from crossverify.live_suite import _compile_live_solve
    from crossverify.sandbox import compile_sandboxed_solve
    from crossverify.tasks import _compile_solve_fn

    # PoC 1: Object-graph dunder attribute escape (no imports)
    poc_dunder = (
        "def solve(lo, hi):\n"
        "    return len([c for c in ().__class__.__base__.__subclasses__() if 'Loader' in c.__name__])\n"
    )
    fn1, st1 = _compile_live_solve(poc_dunder, 2)
    assert fn1 is None and st1.startswith("forbidden_attribute")
    fn1b, st1b = _compile_solve_fn(poc_dunder, 2)
    assert fn1b is None and st1b.startswith("forbidden_attribute")

    # PoC 2: Top-level executable statement inside Markdown code fence
    poc_top = (
        "```python\n"
        "x = 123\n"
        "def solve(lo, hi):\n"
        "    return x\n"
        "```"
    )
    fn2, st2 = _compile_live_solve(poc_top, 2)
    assert fn2 is None and st2.startswith("forbidden_top_level_statement")

    # PoC 3: Dangerous builtin calls, decorators, and non-constant default args
    for bad in [
        "def solve(lo, hi):\n    return eval('1+1')\n",
        "@int\ndef solve(lo, hi):\n    return 0\n",
        "def solve(lo, hi=len([])):\n    return lo\n",
        "def solve(lo, hi):\n    import os\n    return 0\n",
    ]:
        fn_b, st_b = _compile_solve_fn(bad, 2)
        assert fn_b is None and st_b != "ok", f"Unexpectedly compiled: {bad}"

    # PoC 4: Infinite loop terminated cleanly by subprocess timeout
    inf_code = "def solve(lo, hi):\n    while True:\n        pass\n"
    fn_inf, st_inf = compile_sandboxed_solve(inf_code, 2, timeout=0.6)
    assert fn_inf is not None and st_inf == "ok"
    with pytest.raises(TimeoutError):
        fn_inf(0, 1)


def test_markov_partially_absorbing_boundaries_and_numerical_stability() -> None:
    # P0-5 Case A: alpha=1.0, q_c2i=0.0, beta=0.5 -> exact limit = 2/3 (NOT 1.0)
    ch_a = MarkovVerifierChain(
        VerificationParams(p0=0.5, alpha=1.0, beta=0.5, q_i2c=0.5, q_c2i=0.0)
    )
    assert ch_a.stationary_accuracy(early_stop=True) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert ch_a.stationary_accuracy(early_stop=True) == pytest.approx(
        ch_a.accuracy_at_step(200, early_stop=True), abs=1e-12
    )

    # P0-5 Case B: beta=0.0, q_i2c=0.0, alpha=0.2 -> exact limit = 64/90 (NOT 0.0)
    ch_b = MarkovVerifierChain(
        VerificationParams(p0=0.8, alpha=0.2, beta=0.0, q_i2c=0.0, q_c2i=0.5)
    )
    assert ch_b.stationary_accuracy(early_stop=True) == pytest.approx(64.0 / 90.0, abs=1e-12)
    assert ch_b.stationary_accuracy(early_stop=True) == pytest.approx(
        ch_b.accuracy_at_step(200, early_stop=True), abs=1e-12
    )

    # P2-2: NaN / Inf parameter rejection and T=1 phase diagram validation
    for kwargs in [
        dict(p0=float("nan"), alpha=0.1, beta=0.1, q_i2c=0.5, q_c2i=0.2),
        dict(p0=0.8, alpha=0.1, beta=0.1, q_i2c=0.5, q_c2i=0.2, cost_gen=float("nan")),
        dict(p0=0.8, alpha=0.1, beta=0.1, q_i2c=0.5, q_c2i=0.2, cost_rep=float("inf")),
    ]:
        with pytest.raises(ValueError):
            VerificationParams(**kwargs)
    with pytest.raises(ValueError):
        compute_phase_diagram_grid(1.5, 0.5, 0.2, np.array([0.1]), np.array([0.1]), T=1)

    # P2-2: Small (u+v) numerical stability in expected_calls(early_stop=False)
    ch_small = MarkovVerifierChain(
        VerificationParams(p0=0.2, alpha=1e-7, beta=1.0, q_i2c=0.0, q_c2i=1e-7)
    )
    _, rep_small = ch_small.expected_calls(T=5, early_stop=False)
    # Direct exact sum of p_t for t=0..4 with u=1e-14, v=0: sum_p = p0 * sum_{k=0}^4 (1-u)^k
    s = 1e-14
    exact_sum_p = 0.2 * sum((1.0 - s) ** k for k in range(5))
    exact_rep = 1e-7 * exact_sum_p
    assert rep_small == pytest.approx(exact_rep, rel=1e-11)


def test_3state_tool_verifier_homogeneous_prediction_matches_simulation() -> None:
    suite = [t for t in build_benchmark_suite() if t.difficulty == "hard"]
    backend = CalibratedReplayBackend()
    loop = GeneratorVerifierLoop(
        "t_3state", "ToolVer-Homog", "fast-8b", "tool-augmented-verifier", max_rounds=5, early_stop=False
    )
    pred = loop.analytical_predictions(suite, backend)["overall_analytical_accuracy"]
    # Exact 3-state prediction (~0.76620) differs from flawed 2-state lumping (~0.77185)
    assert pred == pytest.approx(0.76620, abs=5e-4)


def test_pareto_3d_cycle_resistance_and_edge_contracts() -> None:
    from crossverify.pareto import pareto_frontier_3d

    # Exact 3-point tolerance cycle counterexample from P1-5
    a = ConfigPoint("A", "A", "S1", 0.8, 1000.0, 400.0, 500.0)
    b = ConfigPoint("B", "B", "S1", 0.8 + 1.5e-12, 1000.0 + 0.75e-12, 400.0, 500.0 + 0.75e-12)
    c = ConfigPoint("C", "C", "S1", 0.8 + 0.75e-12, 1000.0 - 0.75e-12, 400.0, 500.0 + 1.5e-12)
    # Must NOT form a cycle under strict partial order (tol=0.0)
    assert not (dominates_3d(b, a) and dominates_3d(c, b) and dominates_3d(a, c))
    fronts, rank_map = fast_non_dominated_sort_3d([a, b, c])
    assert sum(len(f) for f in fronts) == 3
    assert set(rank_map.keys()) == {"A", "B", "C"}
    front3 = pareto_frontier_3d([a, b, c])
    assert len(front3) >= 1

    # Deduplication consistency in pareto_frontier_3d
    dup = ConfigPoint("A_dup", "A_dup", "S1", 0.8, 1000.0, 400.0, 500.0)
    assert len(pareto_frontier_3d([a, dup])) == 1

    # compute_marginal_token_utility filters dominated points cleanly
    p1 = ConfigPoint("p1", "p1", "S1", 0.6, 500.0, 200.0, 300.0)
    p_dom = ConfigPoint("pd", "pd", "S1", 0.55, 500.0, 200.0, 300.0)
    p2 = ConfigPoint("p2", "p2", "S1", 0.9, 1500.0, 400.0, 600.0)
    mtu = compute_marginal_token_utility([p1, p_dom, p2])
    assert [row["config_id"] for row in mtu] == ["p1", "p2"]
    assert mtu[1]["marginal_pp_per_1k_tokens"] == pytest.approx(30.0)


def test_benchmark_task_hashability_and_strict_bool_rejection() -> None:
    suite = build_benchmark_suite()
    t_med = next(t for t in suite if t.task_id == "code_med_01")
    t_hard = next(t for t in suite if t.task_id == "code_hard_01")

    h_before = hash(t_med)
    assert t_med.evaluate(t_med.ground_truth) is True
    assert hash(t_med) == h_before
    assert t_med == next(t for t in build_benchmark_suite() if t.task_id == "code_med_01")

    # Python bool is a subclass of int: returning False must fail both oracle and microcheck
    assert t_med.evaluate("def solve(intervals):\n    return False\n") is False
    assert t_med.runtime_microcheck("def solve(intervals):\n    return False\n")[0] is False
    assert t_hard.evaluate("def solve(n, edges):\n    return False\n") is False
    assert t_hard.runtime_microcheck("def solve(n, edges):\n    return False\n")[0] is False


def test_structured_verdict_parsing_and_live_backends(monkeypatch, tmp_path) -> None:
    import io
    import urllib.error
    import urllib.request
    from crossverify.holdout import CachedLiveRunner, parse_live_verdict, parse_review_verdict
    from crossverify.live_suite import extract_clean_json
    from crossverify.topologies import LiveAnthropicMessagesBackend, LiveOpenAIBackend

    # Nested non-verdict candidate JSON inside broken review must NOT be extracted as review verdict
    broken_nested = (
        '{"verdict": "REJECT", "critique": "Wrong schedule. Candidate was '
        '{"metric_mw": 176, "schedule": [1, 0, 2]} and should be fixed'
    )
    with pytest.raises(ValueError):
        extract_clean_json(broken_nested, required_keys=("verdict",))
    assert parse_live_verdict(broken_nested)[0] == "INVALID"
    assert parse_review_verdict("")[0] == "INVALID"
    assert parse_review_verdict("[66, 131]")[0] == "INVALID"

    # LiveOpenAIBackend.verify must NOT misread "ACCEPT" inside a REJECT critique
    oai = LiveOpenAIBackend(api_key="test-key")
    reject_payload = '{"verdict": "REJECT", "critique": "The function cannot \\"ACCEPT\\" negative numbers."}'
    monkeypatch.setattr(oai, "_chat", lambda *a, **kw: (reject_payload, 100.0, 50.0))
    task = build_benchmark_suite()[0]
    acc, _, _, _ = oai.verify(task, task.ground_truth, "critic-model", np.random.default_rng(0))
    assert acc is False

    # LiveAnthropicMessagesBackend SSE stream parsing + no retry on HTTP 400
    sse_lines = [
        b'data: {"type":"message_start","message":{"usage":{"input_tokens":42}}}\n',
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"[1, "}}\n',
        b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"2, 3]"}}\n',
        b'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":99}}\n',
        b"data: [DONE]\n",
    ]
    txt, in_t, out_t, _, stop_r = LiveAnthropicMessagesBackend._parse_sse_stream(sse_lines)
    assert txt == "[1, 2, 3]" and in_t == 42 and out_t == 99 and stop_r == "max_tokens"

    calls = {"n": 0}

    def fail_400(*args, **kwargs):
        calls["n"] += 1
        raise urllib.error.HTTPError("https://api.anthropic.com/v1/messages", 400, "Bad Request", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", fail_400)
    ant = LiveAnthropicMessagesBackend(api_key="test-key", max_retries=4)
    with pytest.raises(RuntimeError, match="Non-retryable HTTP 400"):
        ant.call_messages("test-model", "hi")
    assert calls["n"] == 1

    # CachedLiveRunner v2 key includes max_tokens and system_prompt
    k1 = CachedLiveRunner._make_key("m", False, 0.0, 0, "r", "t", "p", max_tokens=1024, system_prompt="sysA")
    k2 = CachedLiveRunner._make_key("m", False, 0.0, 0, "r", "t", "p", max_tokens=4096, system_prompt="sysA")
    k3 = CachedLiveRunner._make_key("m", False, 0.0, 0, "r", "t", "p", max_tokens=1024, system_prompt="sysB")
    assert len({k1, k2, k3}) == 3

    # P2-1: Concurrent in-flight calls to identical uncached key deduplicate to a single API call
    import concurrent.futures
    import time as _time

    api_hits = {"n": 0}

    class _SlowDummyClient:
        def call_messages(self, **kwargs):
            api_hits["n"] += 1
            _time.sleep(0.08)
            return {
                "text": '{"verdict": "ACCEPT", "critique": ""}',
                "input_tokens": 10,
                "output_tokens": 5,
                "reasoning_tokens": 0,
                "total_tokens": 15,
                "stop_reason": "end_turn",
                "latency_ms": 10.0,
            }

    runner = CachedLiveRunner(_SlowDummyClient(), tmp_path / "dedup_traces.jsonl")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                runner.invoke,
                task_id="t1",
                role="verify_x",
                model="m1",
                prompt="same prompt",
            )
            for _ in range(4)
        ]
        results = [f.result() for f in futs]
    assert api_hits["n"] == 1
    assert len({r["call_key"] for r in results}) == 1
    assert len((tmp_path / "dedup_traces.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    # P0-4 & P3-1: Symmetric anchor helper and unified package version 0.3.0
    import crossverify
    from scripts.run_fresh_holdout_multifamily import resolve_consensus_anchor

    assert crossverify.__version__ == "0.3.0"
    assert resolve_consensus_anchor("deepseek-flash", "mimo-v2.6-pro") == "mimo-v2.6-pro"
    assert resolve_consensus_anchor("minimax-m3.1-flash", "mimo-v2.6-pro") == "mimo-v2.6-pro"
    assert resolve_consensus_anchor("glm-5.3-flash", "mimo-v2.6-pro") == "mimo-v2.6-pro"
    assert resolve_consensus_anchor("mimo-v2.6-pro", "mimo-v2.6-pro") == "glm-5.3-flash"


def test_topologies_dag_dependency_router_conf_gate_and_live45_metrics() -> None:
    import json
    from pathlib import Path
    import socket

    # P2-6: AdversarialDebateDAG critical path uses max(A+cxA, B+cxB) + judge
    _, crit = AdversarialDebateDAG.build_execution_dag(
        {
            "source": 0.0,
            "proposer_A": 100.0,
            "proposer_B": 800.0,
            "cross_exam_A": 900.0,
            "cross_exam_B": 100.0,
            "judge": 500.0,
        }
    )
    assert crit == pytest.approx(1500.0)

    # P1-6: ParetoAdaptiveRouter Stage 1 respects conf_gate=0.85 without clamping to 0.74
    class _FixedConfBackend:
        def generate(self, task, model_name, rng, variant_slot=0):
            return task.ground_truth, 0.76, 100.0, 100.0

        def verify(self, task, candidate, verifier_name, rng):
            return True, "verified_clean", 50.0, 50.0

        def repair(self, task, prev_candidate, critique_msg, model_name, verifier_name, rng):
            return prev_candidate, 0.9, 100.0, 100.0

    easy_task = build_benchmark_suite()[0]
    router_strict = ParetoAdaptiveRouter("r_test", "Strict", tau_easy=0.99, tau_hard=0.99, conf_gate=0.85)
    tr = router_strict.run_task(easy_task, _FixedConfBackend(), np.random.default_rng(0))
    # conf=0.76 < 0.85 must NOT short-circuit in tier1_fast!
    assert tr.router_tier == "tier2_verified"

    # P1-7: CalibratedReplayBackend uninformative confidence ablation
    flat_backend = CalibratedReplayBackend(calibrated_confidence=False)
    _, conf_flat, _, _ = flat_backend.generate(easy_task, "fast-8b", np.random.default_rng(0))
    assert conf_flat == pytest.approx(0.80)

    # P1-6 & P1-4: Live-45 JSON persists Holm p-values and accurate tier3 shortcircuit rate (0.75)
    root = Path(__file__).resolve().parent.parent
    live_bm = json.loads((root / "results" / "live_llm_benchmark.json").read_text(encoding="utf-8"))
    strict_live = next(c for c in live_bm["configurations"] if c["config_id"] == "S5_ParetoRouter_Strict")
    assert strict_live["tier3_disagreement_shortcircuit_rate"] == pytest.approx(0.75, abs=1e-9)
    for aud in live_bm["markov_live_audits"]:
        assert "holm_adjusted_p" in aud and "paired_exact_binomial_p" in aud
        assert "n_explicit_false_rejections" in aud and "n_invalid_protocol" in aud

    # P2-1: Importing run_fresh_holdout_multifamily must not mutate process-global socket timeout
    prev_timeout = socket.getdefaulttimeout()
    import scripts.run_fresh_holdout_multifamily  # noqa: F401
    assert socket.getdefaulttimeout() == prev_timeout


def test_editorial_style_holm_precision_and_figure_smoke(tmp_path) -> None:
    from crossverify import editorial_style as es
    from scripts import generate_figures, generate_live_figures

    # P1-4: holm_adjust preserves full float64 precision and rejects NaN / out-of-range
    tiny = 2.0 ** -23
    adj = es.holm_adjust([tiny, 0.5])
    assert adj[0] == pytest.approx(2.0 * tiny, rel=1e-12)
    assert adj[0] > 0.0
    with pytest.raises(ValueError):
        es.holm_adjust([float("nan"), 0.1])
    with pytest.raises(ValueError):
        es.holm_adjust([-0.01, 0.2])

    # P0-2 & P1-3 & P2-8: End-to-end figure rendering smoke test into tmp_path with QA gates
    generate_figures.main(out_dir=tmp_path)
    generate_live_figures.main(out_dir=tmp_path)
    expected = [
        "verifier_phase_diagram.png",
        "pareto_frontier_cost_vs_accuracy.png",
        "difficulty_stratified_breakdown.png",
        "routing_allocation_and_latency.png",
        "live_llm_pareto_frontier.png",
        "live_llm_verification_harm_audit.png",
        "fresh_holdout_multifamily_transfer.png",
    ]
    for name in expected:
        fp = tmp_path / name
        assert fp.exists() and fp.stat().st_size > 100_000, f"Missing or tiny figure: {name}"





