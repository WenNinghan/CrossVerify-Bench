"""Evaluate all 5 live LLM families, 3x2 Guardrail x Critic factorials, and routing on the frozen 24-question holdout.

Evaluates `data/fresh_holdout.json` (`BANK_HASH = a7598623646ff8012801ee4db2d3e65f675be802ba7686ac4d7344afb28b2e3c`)
without modifying `results/fresh_holdout/`:

1. **Unbatched 1-Question-Per-Call Multi-Family Evaluation (`N = 24`)**:
   Evaluates `deepseek-flash`, `qwen3.8-flash`, `minimax-m3.1-flash`, `mimo-v2.6-pro`, and
   `glm-5.3-flash` via `/v1/messages` with explicit `max_tokens`, `system_hash`, and provider
   `stop_reason` (`end_turn` vs `max_tokens`) persisted in `results/fresh_holdout_multifamily/traces.jsonl`.
2. **Guardrail x Critic Factorial (with Explicit Anchor & Protocol-Failure Auditing)**:
   Crosses Guardrail Mode (`none`, `microcheck_only`, `microcheck_plus_consensus`) with
   Critic Family (`qwen3.8-flash`, `glm-5.3-flash`) across 5 `(generator, critic)` pairs (15 cells).
   - Separates explicit `REJECT` verdicts from malformed/truncated `INVALID` protocol failures
     (default `--invalid-policy keep_initial`, matching `scripts/run_fresh_holdout.py`).
   - Supports symmetric `--anchor-model` configuration for future runs AND explicitly discloses the
     archived asymmetric anchor assignment (`mimo-v2.6-pro` for `glm-5.3-flash` vs `qwen3.8-flash`
     for `deepseek-flash`/`minimax-m3.1-flash`), paired with a full offline `symmetric_strong_anchor_ablation`
     applying `mimo-v2.6-pro` uniformly to all 5 pairs.
3. **Out-of-Suite Routing vs 3-Family Debate DAG**:
   Evaluates `S4_Debate_3Family`, `S5_ParetoRouter_Eco_ZeroRefit`, and
   `S5_ParetoRouter_Strict_ZeroRefit` (using a hand-specified 430-char prompt-length cutoff—NOT
   fitted by Live-45, which used 5-fold CV `extract_prompt_features` quantiles—and reporting the
   exact short-prompt `<= 430` vs long-prompt `> 430` cost split).

Replay 100% offline with `--offline` (`python scripts/run_fresh_holdout_multifamily.py --offline`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crossverify.editorial_style import (
    exact_binomial_two_sided_p,
    holm_adjust,
    paired_bootstrap_pp,
)
from crossverify.holdout import (
    BANK_HASH,
    HoldoutLiveClient,
    PROMPT_VERSION,
    SYSTEM_HASH,
    SYSTEM_PROMPT,
    holdout_zero_oracle_microcheck,
    parse_int_array,
    parse_review_verdict,
    stable_hash as stable_bank_hash,
)

BANK_PATH = ROOT / "data" / "fresh_holdout.json"
OUT_DIR = ROOT / "results" / "fresh_holdout_multifamily"
TRACE_PATH = OUT_DIR / "traces.jsonl"
REPORT_PATH = OUT_DIR / "benchmark.json"

MODELS_5 = [
    "deepseek-flash",
    "qwen3.8-flash",
    "minimax-m3.1-flash",
    "mimo-v2.6-pro",
    "glm-5.3-flash",
]


def _gen_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Question ({item['id']}):\n{item['prompt']}\n\n"
        "Output ONLY the final JSON array of integers (e.g. [1, 2, 3]), with no prose."
    )


def _rev_prompt(
    item: Dict[str, Any],
    cand_str: str,
    micro_note: str = "",
    reasoning_first: bool = False,
) -> str:
    extra = f"\nDeterministic schema check note: {micro_note}\n" if micro_note else ""
    if reasoning_first:
        return (
            f"Question ({item['id']}):\n{item['prompt']}\n\n"
            f"Proposed Answer:\n{cand_str}\n{extra}\n"
            "First independently verify every step, boundary rule, tie-breaker, and fraction reduction, "
            "then give your verdict.\n"
            'Return ONLY a JSON object `{"reason": "concise specific mathematical check", "verdict": "ACCEPT" | "REJECT"}`.'
        )
    return (
        f"Question ({item['id']}):\n{item['prompt']}\n\n"
        f"Proposed Answer:\n{cand_str}\n{extra}\n"
        "Independently verify every step, boundary rule, tie-breaker, and fraction reduction. "
        'Return ONLY a JSON object `{"verdict": "ACCEPT" | "REJECT", "reason": "concise specific mathematical check"}`.'
    )


def _rep_prompt(item: Dict[str, Any], prev_str: str, critique: str) -> str:
    return (
        f"Question ({item['id']}):\n{item['prompt']}\n\n"
        f"Previous Proposed Answer:\n{prev_str}\n\n"
        f"Reviewer Critique:\n{critique}\n\n"
        "Carefully re-solve the problem from scratch, checking whether the critique is valid. "
        "Output ONLY the final JSON array of integers."
    )


def _debate_judge_prompt(
    item: Dict[str, Any], cands: List[Tuple[str, str, bool, str]]
) -> str:
    lines = [
        f"Question ({item['id']}):\n{item['prompt']}\n",
        "Candidate Solutions from 3 Independent Models:",
    ]
    for idx, (m_name, ans_s, ok_m, reason_m) in enumerate(cands, start=1):
        lines.append(f"  Candidate {idx} ({m_name}): {ans_s}  [structural_check={ok_m}: {reason_m}]")
    lines.append(
        "\nVerify the underlying mathematics and output ONLY the exact final JSON array of integers."
    )
    return "\n".join(lines)


def resolve_consensus_anchor(generator_model: str, anchor_mode: str) -> str:
    """Resolve the cross-family consensus anchor model for a generator.

    - When ``anchor_mode == 'archived'``: reproduces the archived Holdout-24 assignment
      (``mimo-v2.6-pro`` for ``glm-5.3-flash`` / ``qwen3.8-flash``, and ``qwen3.8-flash``
      for ``deepseek-flash`` / ``minimax-m3.1-flash``). This asymmetry is explicitly recorded
      in every output row and contrasted against a uniform strong-anchor ablation.
    - When ``anchor_mode`` is a specific model name (e.g., ``'mimo-v2.6-pro'``): uses that
      exact anchor symmetrically for all generators (falling back to ``'glm-5.3-flash'``
      only if ``generator_model == anchor_mode`` so the anchor remains cross-family).
    """
    if anchor_mode == "archived":
        return "mimo-v2.6-pro" if generator_model in ("qwen3.8-flash", "glm-5.3-flash") else "qwen3.8-flash"
    if anchor_mode == generator_model:
        return "glm-5.3-flash" if anchor_mode != "glm-5.3-flash" else "mimo-v2.6-pro"
    return anchor_mode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true", help="Score strictly from saved traces without API calls.")
    ap.add_argument(
        "--anchor-model",
        default="archived",
        choices=["archived", *MODELS_5],
        help="Consensus anchor assignment: 'archived' (asymmetric historical design) or a symmetric model ID (e.g., mimo-v2.6-pro).",
    )
    ap.add_argument(
        "--invalid-policy",
        default="keep_initial",
        choices=["keep_initial", "treat_as_reject"],
        help="How to handle INVALID (malformed/empty/truncated) review verdicts. Default 'keep_initial' matches scripts/run_fresh_holdout.py.",
    )
    ap.add_argument("--reasoning-first", action="store_true", help="Use reason-before-verdict review prompt for new live calls.")
    ap.add_argument("--dry-run", action="store_true", help="Compute and print summary without writing benchmark.json.")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional directory to write benchmark.json.")
    args = ap.parse_args()

    bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
    actual_hash = stable_bank_hash(bank)
    if actual_hash != BANK_HASH:
        raise ValueError(f"fresh_holdout.json hash mismatch: {actual_hash} != {BANK_HASH}")

    api_key = "" if args.offline else os.environ.get("CROSSVERIFY_API_KEY", "")
    base_url = os.environ.get("CROSSVERIFY_BASE_URL", "https://api.anthropic.com")
    client = HoldoutLiveClient(api_key=api_key, base_url=base_url, trace_path=TRACE_PATH, offline=args.offline)

    # ------------------------------------------------------------------
    # Step 1: Collect / Replay Single-Pass Generations (5 families x 24 items = 120 calls)
    # ------------------------------------------------------------------
    gen_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gen_jobs = [(m, item) for m in MODELS_5 for item in bank]
    if not args.offline:
        print(f"[Holdout-MF] Running {len(gen_jobs)} single-pass calls across 5 families...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(client.invoke, m, "generate", item["id"], _gen_prompt(item)): (m, item["id"])
            for m, item in gen_jobs
        }
        for i_done, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
            gen_records[fut_map[fut]] = fut.result()
            if not args.offline and (i_done % 24 == 0 or i_done == len(gen_jobs)):
                print(f"  [Step 1] {i_done}/{len(gen_jobs)} single-pass calls done", flush=True)

    # Step 1b: Matched reasoning-enabled control for deepseek-flash & qwen3.8-flash (48 calls)
    think_on_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    think_jobs = [(m, item) for m in ("deepseek-flash", "qwen3.8-flash") for item in bank]
    if not args.offline:
        print(f"[Holdout-MF] Running {len(think_jobs)} matched thinking-enabled control calls...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_th = {
            ex.submit(
                client.invoke,
                m,
                "generate_think_on",
                item["id"],
                _gen_prompt(item),
                False,
                8192,
            ): (m, item["id"])
            for m, item in think_jobs
        }
        for i_done, fut in enumerate(concurrent.futures.as_completed(fut_th), 1):
            think_on_records[fut_th[fut]] = fut.result()
            if not args.offline and (i_done % 24 == 0 or i_done == len(think_jobs)):
                print(f"  [Step 1b] {i_done}/{len(think_jobs)} thinking-enabled calls done", flush=True)

    # ------------------------------------------------------------------
    # Step 2: Collect / Replay Reviews across 5 (Gen x Critic) pairs
    #   Note: glm-5.3-flash was evaluated only against critic qwen3.8-flash (not glm self-critic),
    #   forming 5 generator x critic pairs x 3 guardrail modes = 15 factorial cells.
    # ------------------------------------------------------------------
    gen_critic_pairs = [
        ("deepseek-flash", "qwen3.8-flash"),
        ("deepseek-flash", "glm-5.3-flash"),
        ("minimax-m3.1-flash", "qwen3.8-flash"),
        ("minimax-m3.1-flash", "glm-5.3-flash"),
        ("glm-5.3-flash", "qwen3.8-flash"),
    ]

    rev_records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    rev_jobs = []
    for g_mod, c_mod in gen_critic_pairs:
        for item in bank:
            iid = item["id"]
            g_rec = gen_records[(g_mod, iid)]
            arr0 = parse_int_array(g_rec["text"])
            cand_s = json.dumps(arr0) if arr0 is not None else g_rec["text"][:240]
            rev_jobs.append((g_mod, c_mod, item, cand_s))

    if not args.offline:
        print(f"[Holdout-MF] Running {len(rev_jobs)} critic calls...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(
                client.invoke,
                c_mod,
                f"review_of_{g_mod}",
                item["id"],
                _rev_prompt(item, cand_s, reasoning_first=args.reasoning_first),
            ): (g_mod, c_mod, item["id"])
            for g_mod, c_mod, item, cand_s in rev_jobs
        }
        for i_done, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
            rev_records[fut_map[fut]] = fut.result()
            if not args.offline and (i_done % 24 == 0 or i_done == len(rev_jobs)):
                print(f"  [Step 2] {i_done}/{len(rev_jobs)} critic calls done", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Collect / Replay Conditional Repairs (LLM-critique + microcheck-fail)
    # ------------------------------------------------------------------
    rep_llm_records: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    rep_micro_records: Dict[Tuple[str, str], Dict[str, Any]] = {}
    rep_jobs_llm = []
    rep_jobs_micro = []

    for g_mod in ("deepseek-flash", "minimax-m3.1-flash", "glm-5.3-flash"):
        for item in bank:
            iid = item["id"]
            g_rec = gen_records[(g_mod, iid)]
            ok_m, reason_m = holdout_zero_oracle_microcheck(item, g_rec["text"])
            if not ok_m:
                arr0 = parse_int_array(g_rec["text"])
                cand_s = json.dumps(arr0) if arr0 is not None else g_rec["text"][:240]
                rep_jobs_micro.append(
                    (g_mod, item, cand_s, f"Structural schema/invariant violation: {reason_m}")
                )

    for g_mod, c_mod in gen_critic_pairs:
        for item in bank:
            iid = item["id"]
            rv = rev_records[(g_mod, c_mod, iid)]
            verd, reason = parse_review_verdict(rv["text"])
            needs_repair = (verd == "REJECT") or (
                args.invalid_policy == "treat_as_reject" and verd == "INVALID"
            )
            if needs_repair:
                g_rec = gen_records[(g_mod, iid)]
                arr0 = parse_int_array(g_rec["text"])
                cand_s = json.dumps(arr0) if arr0 is not None else g_rec["text"][:240]
                crit_msg = reason if reason else rv["text"][:300]
                rep_jobs_llm.append((g_mod, c_mod, item, cand_s, crit_msg))

    # 3-family Debate Judge calls (on items where the 3 proposers do not all agree)
    debate_judge_records: Dict[str, Dict[str, Any]] = {}
    debate_jobs = []
    debate_proposers = ("deepseek-flash", "minimax-m3.1-flash", "mimo-v2.6-pro")
    for item in bank:
        iid = item["id"]
        cands_info = []
        valid_tuples = []
        for pm in debate_proposers:
            txt = gen_records[(pm, iid)]["text"]
            arr = parse_int_array(txt)
            ok_m, r_m = holdout_zero_oracle_microcheck(item, arr if arr is not None else txt)
            s_disp = json.dumps(arr) if arr is not None else txt[:160]
            cands_info.append((pm, s_disp, ok_m, r_m))
            if arr is not None and ok_m:
                valid_tuples.append(tuple(arr))
        if not (len(valid_tuples) == 3 and len(set(valid_tuples)) == 1):
            debate_jobs.append((item, cands_info))

    def _invoke_repair_llm(
        g_mod: str, c_mod: str, item: Dict[str, Any], cs: str, crit: str
    ) -> Dict[str, Any]:
        role = f"repair_from_{c_mod}"
        prompt = _rep_prompt(item, cs, crit)
        try:
            return client.invoke(g_mod, role, item["id"], prompt)
        except RuntimeError:
            if args.offline:
                # Archived F18 repair trace used raw review prefix before structured reason extraction
                archived = client.lookup_archived_triple(g_mod, role, item["id"])
                if archived is not None:
                    return archived
            raise

    if not args.offline:
        print(
            f"[Holdout-MF] Running {len(rep_jobs_micro)} micro-repairs, "
            f"{len(rep_jobs_llm)} critic-repairs, and {len(debate_jobs)} debate-judge calls..."
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_micro = {
            ex.submit(
                client.invoke, g_mod, "repair_microcheck", item["id"], _rep_prompt(item, cs, crit)
            ): (g_mod, item["id"])
            for g_mod, item, cs, crit in rep_jobs_micro
        }
        f_llm = {
            ex.submit(_invoke_repair_llm, g_mod, c_mod, item, cs, crit): (g_mod, c_mod, item["id"])
            for g_mod, c_mod, item, cs, crit in rep_jobs_llm
        }
        f_deb = {
            ex.submit(
                client.invoke,
                "glm-5.3-flash",
                "debate_judge_3fam",
                item["id"],
                _debate_judge_prompt(item, cinfo),
            ): item["id"]
            for item, cinfo in debate_jobs
        }
        for fut in concurrent.futures.as_completed(f_micro):
            rep_micro_records[f_micro[fut]] = fut.result()
        for fut in concurrent.futures.as_completed(f_llm):
            rep_llm_records[f_llm[fut]] = fut.result()
        for fut in concurrent.futures.as_completed(f_deb):
            debate_judge_records[f_deb[fut]] = fut.result()

    # ------------------------------------------------------------------
    # Step 4: Score Single-Pass Baselines (5 Model Families)
    # ------------------------------------------------------------------
    single_pass_summary = []
    single_pass_vecs: Dict[str, List[int]] = {}
    for m in MODELS_5:
        correct = 0
        micro_pass = 0
        toks = []
        trunc = 0
        by_dom = {"algorithm": 0, "quantitative": 0, "records": 0}
        vec_m: List[int] = []
        for item in bank:
            rec = gen_records[(m, item["id"])]
            arr = parse_int_array(rec["text"])
            ok_m, _ = holdout_zero_oracle_microcheck(item, arr if arr is not None else rec["text"])
            is_c = arr == item["answer"]
            vec_m.append(int(is_c))
            correct += int(is_c)
            micro_pass += int(ok_m)
            if is_c:
                by_dom[item["domain"]] += 1
            toks.append(rec["total_tokens"])
            trunc += int(rec["stop_reason"] == "max_tokens")
        single_pass_vecs[m] = vec_m
        single_pass_summary.append(
            {
                "model": m,
                "correct": correct,
                "total": len(bank),
                "accuracy": round(correct / len(bank), 4),
                "structural_microcheck_pass": micro_pass,
                "truncated_max_tokens": trunc,
                "mean_tokens": round(sum(toks) / len(toks), 1),
                "correct_by_domain_of_8": by_dom,
            }
        )

    # ------------------------------------------------------------------
    # Step 5: Score Full 15-Cell Guardrail x Critic Factorial
    #   Guardrail modes:
    #     - "none": Critic reviews initial answer; explicit REJECT triggers repair unconditionally
    #       (INVALID retains initial answer under default 'keep_initial' policy).
    #     - "microcheck_only": Pre-filter invalid schema/invariant (0 critic tokens) + revert repair if
    #       repair violates zero-oracle structural microcheck.
    #     - "microcheck_plus_consensus": Same + if initial answer passes microcheck AND agrees
    #       identically with `anchor_mod = resolve_consensus_anchor(g_mod, anchor_mode)`, lock the
    #       answer without invoking the critic.
    #       NOTE: In `anchor_mode == 'archived'`, `anchor_mod` is `mimo-v2.6-pro` (21/24, thinking on)
    #       for `glm-5.3-flash` and `qwen3.8-flash` (0/24, thinking off) for `deepseek-flash` and
    #       `minimax-m3.1-flash`. Every row explicitly records `consensus_anchor_model` and lock counts,
    #       and `symmetric_strong_anchor_ablation` evaluates uniform `mimo-v2.6-pro` across all 5 pairs.
    # ------------------------------------------------------------------
    def _score_factorial(
        anchor_mode: str,
        guard_modes: Tuple[str, ...] = ("none", "microcheck_only", "microcheck_plus_consensus"),
    ) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, str], List[int]]]:
        rows: List[Dict[str, Any]] = []
        vecs: Dict[Tuple[str, str, str], List[int]] = {}
        for g_mod, c_mod in gen_critic_pairs:
            anchor_mod = resolve_consensus_anchor(g_mod, anchor_mode)
            for guard_mode in guard_modes:
                c_before = c_after = fixed = broken = 0
                explicit_false_rej = invalid_tot = invalid_on_c = invalid_on_i = 0
                init_c_total = init_i_total = false_acc = 0
                locks = locks_correct = locks_wrong = 0
                verdict_parse_ok = verdict_calls = 0
                tok_list: List[float] = []
                after_vec: List[int] = []

                for item in bank:
                    iid = item["id"]
                    g_rec = gen_records[(g_mod, iid)]
                    arr0 = parse_int_array(g_rec["text"])
                    was_c = arr0 == item["answer"]
                    c_before += int(was_c)
                    if was_c:
                        init_c_total += 1
                    else:
                        init_i_total += 1

                    tot_tok = g_rec["total_tokens"]
                    ok0, _ = holdout_zero_oracle_microcheck(item, arr0 if arr0 is not None else g_rec["text"])

                    if guard_mode in ("microcheck_only", "microcheck_plus_consensus") and not ok0:
                        rep_m = rep_micro_records[(g_mod, iid)]
                        tot_tok += rep_m["total_tokens"]
                        arr_final = parse_int_array(rep_m["text"])
                    else:
                        locked = False
                        if guard_mode == "microcheck_plus_consensus":
                            anc_rec = gen_records[(anchor_mod, iid)]
                            tot_tok += anc_rec["total_tokens"]
                            arr_anc = parse_int_array(anc_rec["text"])
                            ok_anc, _ = holdout_zero_oracle_microcheck(
                                item, arr_anc if arr_anc is not None else anc_rec["text"]
                            )
                            if ok0 and ok_anc and arr0 == arr_anc:
                                arr_final = arr0
                                locked = True
                                locks += 1
                                if was_c:
                                    locks_correct += 1
                                else:
                                    locks_wrong += 1

                        if not locked:
                            rv = rev_records[(g_mod, c_mod, iid)]
                            tot_tok += rv["total_tokens"]
                            verdict_calls += 1
                            verd, _ = parse_review_verdict(rv["text"])
                            if verd in ("ACCEPT", "REJECT"):
                                verdict_parse_ok += 1

                            if verd == "ACCEPT":
                                if not was_c:
                                    false_acc += 1
                                arr_final = arr0
                            elif verd == "REJECT":
                                if was_c:
                                    explicit_false_rej += 1
                                rep_l = rep_llm_records[(g_mod, c_mod, iid)]
                                tot_tok += rep_l["total_tokens"]
                                arr_rep = parse_int_array(rep_l["text"])
                                if guard_mode in ("microcheck_only", "microcheck_plus_consensus"):
                                    ok_rep, _ = holdout_zero_oracle_microcheck(
                                        item, arr_rep if arr_rep is not None else rep_l["text"]
                                    )
                                    arr_final = arr_rep if ok_rep else arr0
                                else:
                                    arr_final = arr_rep
                            else:
                                # INVALID protocol failure (empty/truncated/malformed JSON)
                                invalid_tot += 1
                                if was_c:
                                    invalid_on_c += 1
                                else:
                                    invalid_on_i += 1
                                if args.invalid_policy == "treat_as_reject":
                                    rep_l = rep_llm_records[(g_mod, c_mod, iid)]
                                    tot_tok += rep_l["total_tokens"]
                                    arr_rep = parse_int_array(rep_l["text"])
                                    if guard_mode in ("microcheck_only", "microcheck_plus_consensus"):
                                        ok_rep, _ = holdout_zero_oracle_microcheck(
                                            item, arr_rep if arr_rep is not None else rep_l["text"]
                                        )
                                        arr_final = arr_rep if ok_rep else arr0
                                    else:
                                        arr_final = arr_rep
                                else:
                                    arr_final = arr0

                    now_c = arr_final == item["answer"]
                    after_vec.append(int(now_c))
                    c_after += int(now_c)
                    if (not was_c) and now_c:
                        fixed += 1
                    elif was_c and (not now_c):
                        broken += 1
                    tok_list.append(tot_tok)

                vecs[(g_mod, c_mod, guard_mode)] = after_vec
                d_pp, ci_lo, ci_hi = paired_bootstrap_pp(after_vec, single_pass_vecs[g_mod], seed=2026)
                rows.append(
                    {
                        "generator": g_mod,
                        "critic": c_mod,
                        "guardrail": guard_mode,
                        "consensus_anchor_model": anchor_mod if guard_mode == "microcheck_plus_consensus" else None,
                        "consensus_locks": locks,
                        "consensus_locks_correct": locks_correct,
                        "consensus_locks_wrong": locks_wrong,
                        "correct_before": c_before,
                        "correct_after": c_after,
                        "delta_correct": c_after - c_before,
                        "accuracy_before": round(c_before / len(bank), 4),
                        "accuracy_after": round(c_after / len(bank), 4),
                        "delta_pp_bootstrap_95ci": [d_pp, ci_lo, ci_hi],
                        "fixed_wrong_to_right": fixed,
                        "broken_right_to_wrong": broken,
                        "paired_exact_binomial_p": exact_binomial_two_sided_p(fixed, broken),
                        "explicit_false_rejections_of_correct": f"{explicit_false_rej}/{init_c_total}",
                        "false_rejections_of_correct": f"{explicit_false_rej}/{init_c_total}",
                        "invalid_protocol_reviews": f"{invalid_tot}/{verdict_calls}",
                        "invalid_reviews_on_correct": invalid_on_c,
                        "invalid_reviews_on_incorrect": invalid_on_i,
                        "alpha_hat": round(explicit_false_rej / max(1, init_c_total), 4),
                        "beta_hat": round(false_acc / max(1, init_i_total), 4),
                        "valid_verdict_json": f"{verdict_parse_ok}/{verdict_calls}",
                        "mean_tokens": round(sum(tok_list) / len(tok_list), 1),
                    }
                )
        p_adj_list = holm_adjust([r["paired_exact_binomial_p"] for r in rows])
        for r, padj in zip(rows, p_adj_list):
            r["holm_adjusted_p"] = padj
        return rows, vecs

    factorial_rows, factorial_vecs = _score_factorial(args.anchor_model)
    symmetric_strong_ablation, _ = _score_factorial(
        "mimo-v2.6-pro", guard_modes=("microcheck_plus_consensus",)
    )

    # Matched thinking-enabled vs disabled control summary (unconfounding reasoning budget vs family)
    thinking_control_summary = []
    think_on_vecs: Dict[str, List[int]] = {}
    for m in ("deepseek-flash", "qwen3.8-flash"):
        off_vec, on_vec = [], []
        tok_off, tok_on = [], []
        trunc_on = 0
        micro_on = 0
        for item in bank:
            r_off = gen_records[(m, item["id"])]
            r_on = think_on_records[(m, item["id"])]
            a_off = parse_int_array(r_off["text"])
            a_on = parse_int_array(r_on["text"])
            ok_on, _ = holdout_zero_oracle_microcheck(item, a_on if a_on is not None else r_on["text"])
            off_vec.append(int(a_off == item["answer"]))
            on_vec.append(int(a_on == item["answer"]))
            tok_off.append(r_off["total_tokens"])
            tok_on.append(r_on["total_tokens"])
            trunc_on += int(r_on["stop_reason"] == "max_tokens")
            micro_on += int(ok_on)
        think_on_vecs[m] = on_vec
        wins = sum(1 for u, v in zip(off_vec, on_vec) if v == 1 and u == 0)
        losses = sum(1 for u, v in zip(off_vec, on_vec) if v == 0 and u == 1)
        d_pp, ci_lo, ci_hi = paired_bootstrap_pp(on_vec, off_vec, seed=2026)
        thinking_control_summary.append(
            {
                "model": m,
                "no_think_correct": sum(off_vec),
                "think_on_correct": sum(on_vec),
                "think_on_accuracy": round(sum(on_vec) / len(bank), 4),
                "think_on_microcheck_pass": micro_on,
                "think_on_truncations": trunc_on,
                "no_think_mean_tokens": round(sum(tok_off) / len(tok_off), 1),
                "think_on_mean_tokens": round(sum(tok_on) / len(tok_on), 1),
                "wins_think_over_nothink": wins,
                "losses_think_over_nothink": losses,
                "delta_pp_bootstrap_95ci": [d_pp, ci_lo, ci_hi],
                "paired_exact_binomial_p": exact_binomial_two_sided_p(wins, losses),
            }
        )
    th_adj = holm_adjust([x["paired_exact_binomial_p"] for x in thinking_control_summary])
    for x, padj in zip(thinking_control_summary, th_adj):
        x["holm_adjusted_p"] = padj

    # ------------------------------------------------------------------
    # Step 6: Out-of-Suite Heuristic Routing Policies vs 3-Family Debate DAG
    #   NOTE: `HEURISTIC_CHAR_CUTOFF_STRICT = 430` is a hand-specified character-length cutoff
    #   (NOT fitted or exported by Live-45, which used 5-fold CV `extract_prompt_features`
    #   quantiles 0.65 / 0.80 / 0.88). Moreover, `S5_ParetoRouter_Eco_ZeroRefit` does NOT use
    #   this cutoff, and on `S5_ParetoRouter_Strict_ZeroRefit` the `len <= 430` short-prompt path
    #   exhibits a 3.7x cost inversion because non-thinking `qwen3.8-flash` gets 0/24.
    #   Both paths are transparently decomposed in `strict_router_length_split`.
    # ------------------------------------------------------------------
    HEURISTIC_CHAR_CUTOFF_STRICT = 430
    policy_item_correct: Dict[str, List[int]] = {}
    strict_split: Dict[str, Dict[str, Any]] = {
        "short_le_430": {"n": 0, "correct": 0, "early_exits": 0, "early_exit_correct": 0, "tokens": []},
        "long_gt_430": {"n": 0, "correct": 0, "early_exits": 0, "early_exit_correct": 0, "tokens": []},
    }

    def _eval_policy(policy_name: str) -> Dict[str, Any]:
        correct = 0
        toks = []
        early_exits = 0
        early_exit_correct = 0
        item_vec: List[int] = []
        for item in bank:
            iid = item["id"]
            if policy_name == "S4_Debate_3Family":
                r_ds = gen_records[("deepseek-flash", iid)]
                r_mm = gen_records[("minimax-m3.1-flash", iid)]
                r_mi = gen_records[("mimo-v2.6-pro", iid)]
                t_cost = r_ds["total_tokens"] + r_mm["total_tokens"] + r_mi["total_tokens"]
                parsed = []
                for r in (r_ds, r_mm, r_mi):
                    a = parse_int_array(r["text"])
                    ok_m, _ = holdout_zero_oracle_microcheck(item, a if a is not None else r["text"])
                    if a is not None and ok_m:
                        parsed.append(tuple(a))
                if len(parsed) == 3 and len(set(parsed)) == 1:
                    ans = list(parsed[0])
                else:
                    rj = debate_judge_records[iid]
                    t_cost += rj["total_tokens"]
                    ans = parse_int_array(rj["text"])
            elif policy_name == "S5_ParetoRouter_Eco_ZeroRefit":
                r1 = gen_records[("deepseek-flash", iid)]
                r2 = gen_records[("qwen3.8-flash", iid)]
                t_cost = r1["total_tokens"] + r2["total_tokens"]
                a1 = parse_int_array(r1["text"])
                a2 = parse_int_array(r2["text"])
                ok1, _ = holdout_zero_oracle_microcheck(item, a1 if a1 is not None else r1["text"])
                ok2, _ = holdout_zero_oracle_microcheck(item, a2 if a2 is not None else r2["text"])
                if ok1 and ok2 and a1 == a2:
                    ans = a1
                    early_exits += 1
                    early_exit_correct += int(ans == item["answer"])
                else:
                    r3 = gen_records[("glm-5.3-flash", iid)]
                    t_cost += r3["total_tokens"]
                    a3 = parse_int_array(r3["text"])
                    ok3, _ = holdout_zero_oracle_microcheck(item, a3 if a3 is not None else r3["text"])
                    ans = a3 if ok3 else (a2 if ok2 else a1)
            elif policy_name == "S5_ParetoRouter_Strict_ZeroRefit":
                is_short = len(item["prompt"]) <= HEURISTIC_CHAR_CUTOFF_STRICT
                bucket = strict_split["short_le_430" if is_short else "long_gt_430"]
                bucket["n"] += 1
                exited_early = False
                if is_short:
                    r1 = gen_records[("qwen3.8-flash", iid)]
                    r2 = gen_records[("minimax-m3.1-flash", iid)]
                    t_cost = r1["total_tokens"] + r2["total_tokens"]
                    a1 = parse_int_array(r1["text"])
                    a2 = parse_int_array(r2["text"])
                    ok1, _ = holdout_zero_oracle_microcheck(item, a1 if a1 is not None else r1["text"])
                    ok2, _ = holdout_zero_oracle_microcheck(item, a2 if a2 is not None else r2["text"])
                    if ok1 and ok2 and a1 == a2:
                        ans = a1
                        exited_early = True
                    else:
                        r_glm = gen_records[("glm-5.3-flash", iid)]
                        r_mimo = gen_records[("mimo-v2.6-pro", iid)]
                        t_cost += r_glm["total_tokens"] + r_mimo["total_tokens"]
                        cands = []
                        for rx in (r_glm, r_mimo, r2, r1):
                            ax = parse_int_array(rx["text"])
                            okx, _ = holdout_zero_oracle_microcheck(item, ax if ax is not None else rx["text"])
                            if ax is not None and okx:
                                cands.append(tuple(ax))
                        ans = list(max(dict.fromkeys(cands), key=cands.count)) if cands else parse_int_array(r_glm["text"])
                else:
                    r_glm = gen_records[("glm-5.3-flash", iid)]
                    r_mimo = gen_records[("mimo-v2.6-pro", iid)]
                    t_cost = r_glm["total_tokens"] + r_mimo["total_tokens"]
                    a_g = parse_int_array(r_glm["text"])
                    a_m = parse_int_array(r_mimo["text"])
                    ok_g, _ = holdout_zero_oracle_microcheck(item, a_g if a_g is not None else r_glm["text"])
                    ok_m, _ = holdout_zero_oracle_microcheck(item, a_m if a_m is not None else r_mimo["text"])
                    if ok_g and ok_m and a_g == a_m:
                        ans = a_g
                        exited_early = True
                    else:
                        r_mm = gen_records[("minimax-m3.1-flash", iid)]
                        t_cost += r_mm["total_tokens"]
                        a_mm = parse_int_array(r_mm["text"])
                        ok_mm, _ = holdout_zero_oracle_microcheck(item, a_mm if a_mm is not None else r_mm["text"])
                        cands = [tuple(a) for a, ok in ((a_g, ok_g), (a_m, ok_m), (a_mm, ok_mm)) if a is not None and ok]
                        ans = list(max(dict.fromkeys(cands), key=cands.count)) if cands else a_g

                is_c_here = int(ans == item["answer"])
                bucket["correct"] += is_c_here
                bucket["tokens"].append(t_cost)
                if exited_early:
                    early_exits += 1
                    early_exit_correct += is_c_here
                    bucket["early_exits"] += 1
                    bucket["early_exit_correct"] += is_c_here
            else:
                raise ValueError(policy_name)

            is_c_pol = int(ans == item["answer"])
            correct += is_c_pol
            item_vec.append(is_c_pol)
            toks.append(t_cost)

        policy_item_correct[policy_name] = item_vec
        return {
            "policy": policy_name,
            "correct": correct,
            "total": len(bank),
            "accuracy": round(correct / len(bank), 4),
            "mean_tokens": round(sum(toks) / len(toks), 1),
            "early_exit_accepted": f"{early_exit_correct}/{early_exits}" if early_exits else "0/0",
        }

    routing_summary = [
        _eval_policy("S4_Debate_3Family"),
        _eval_policy("S5_ParetoRouter_Eco_ZeroRefit"),
        _eval_policy("S5_ParetoRouter_Strict_ZeroRefit"),
    ]
    strict_split_summary = {
        k: {
            "n_items": v["n"],
            "correct": v["correct"],
            "early_exits": v["early_exits"],
            "early_exit_correct": v["early_exit_correct"],
            "mean_tokens": round(sum(v["tokens"]) / max(len(v["tokens"]), 1), 1),
        }
        for k, v in strict_split.items()
    }

    glm_vec = single_pass_vecs["glm-5.3-flash"]
    mimo_vec = single_pass_vecs["mimo-v2.6-pro"]
    routing_contrasts = []
    for cname, va, vb in [
        ("Strict_vs_Debate", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], policy_item_correct["S4_Debate_3Family"]),
        ("Strict_vs_GLM", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], glm_vec),
        ("Strict_vs_MiMo", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], mimo_vec),
        ("Eco_vs_GLM", policy_item_correct["S5_ParetoRouter_Eco_ZeroRefit"], glm_vec),
    ]:
        w = sum(1 for u, v in zip(va, vb) if u == 1 and v == 0)
        l = sum(1 for u, v in zip(va, vb) if u == 0 and v == 1)
        d_pp, clo, chi = paired_bootstrap_pp(va, vb, seed=2026)
        routing_contrasts.append(
            {
                "contrast": cname,
                "wins": w,
                "losses": l,
                "delta_pp_bootstrap_95ci": [d_pp, clo, chi],
                "paired_exact_binomial_p": exact_binomial_two_sided_p(w, l),
            }
        )
    rc_adj = holm_adjust([x["paired_exact_binomial_p"] for x in routing_contrasts])
    for x, padj in zip(routing_contrasts, rc_adj):
        x["holm_adjusted_p"] = padj

    # Data-driven paired contrast panel (used directly by scripts/generate_live_figures.py)
    fac_by_key = {(r["generator"], r["critic"], r["guardrail"]): r for r in factorial_rows}
    th_by_mod = {r["model"]: r for r in thinking_control_summary}
    rc_by_name = {r["contrast"]: r for r in routing_contrasts}

    glm_cons_vec = factorial_vecs[("glm-5.3-flash", "qwen3.8-flash", "microcheck_plus_consensus")]
    glm_none_vec = factorial_vecs[("glm-5.3-flash", "qwen3.8-flash", "none")]
    w_gc = sum(1 for u, v in zip(glm_cons_vec, glm_none_vec) if u == 1 and v == 0)
    l_gc = sum(1 for u, v in zip(glm_cons_vec, glm_none_vec) if u == 0 and v == 1)
    gc_ci = list(paired_bootstrap_pp(glm_cons_vec, glm_none_vec, seed=2026))
    gc_raw_p = exact_binomial_two_sided_p(w_gc, l_gc)

    paired_contrasts_panel = [
        {
            "id": "qwen_think_vs_nothink",
            "label": "Qwen: think vs. no-think",
            "delta_pp_bootstrap_95ci": th_by_mod["qwen3.8-flash"]["delta_pp_bootstrap_95ci"],
            "wins": th_by_mod["qwen3.8-flash"]["wins_think_over_nothink"],
            "losses": th_by_mod["qwen3.8-flash"]["losses_think_over_nothink"],
            "paired_exact_binomial_p": th_by_mod["qwen3.8-flash"]["paired_exact_binomial_p"],
            "holm_adjusted_p": th_by_mod["qwen3.8-flash"]["holm_adjusted_p"],
            "holm_family": "thinking_control_m2",
            "is_hero": True,
        },
        {
            "id": "deepseek_think_vs_nothink",
            "label": "DeepSeek: think vs. no-think",
            "delta_pp_bootstrap_95ci": th_by_mod["deepseek-flash"]["delta_pp_bootstrap_95ci"],
            "wins": th_by_mod["deepseek-flash"]["wins_think_over_nothink"],
            "losses": th_by_mod["deepseek-flash"]["losses_think_over_nothink"],
            "paired_exact_binomial_p": th_by_mod["deepseek-flash"]["paired_exact_binomial_p"],
            "holm_adjusted_p": th_by_mod["deepseek-flash"]["holm_adjusted_p"],
            "holm_family": "thinking_control_m2",
            "is_hero": True,
        },
        {
            "id": "deepseek_glm_none_vs_init",
            "label": "DeepSeek + GLM vs. initial",
            "delta_pp_bootstrap_95ci": fac_by_key[("deepseek-flash", "glm-5.3-flash", "none")]["delta_pp_bootstrap_95ci"],
            "wins": fac_by_key[("deepseek-flash", "glm-5.3-flash", "none")]["fixed_wrong_to_right"],
            "losses": fac_by_key[("deepseek-flash", "glm-5.3-flash", "none")]["broken_right_to_wrong"],
            "paired_exact_binomial_p": fac_by_key[("deepseek-flash", "glm-5.3-flash", "none")]["paired_exact_binomial_p"],
            "holm_adjusted_p": fac_by_key[("deepseek-flash", "glm-5.3-flash", "none")]["holm_adjusted_p"],
            "holm_family": "factorial_m15",
            "is_hero": False,
        },
        {
            "id": "minimax_glm_none_vs_init",
            "label": "MiniMax + GLM vs. initial",
            "delta_pp_bootstrap_95ci": fac_by_key[("minimax-m3.1-flash", "glm-5.3-flash", "none")]["delta_pp_bootstrap_95ci"],
            "wins": fac_by_key[("minimax-m3.1-flash", "glm-5.3-flash", "none")]["fixed_wrong_to_right"],
            "losses": fac_by_key[("minimax-m3.1-flash", "glm-5.3-flash", "none")]["broken_right_to_wrong"],
            "paired_exact_binomial_p": fac_by_key[("minimax-m3.1-flash", "glm-5.3-flash", "none")]["paired_exact_binomial_p"],
            "holm_adjusted_p": fac_by_key[("minimax-m3.1-flash", "glm-5.3-flash", "none")]["holm_adjusted_p"],
            "holm_family": "factorial_m15",
            "is_hero": False,
        },
        {
            "id": "glm_qwen_consensus_vs_none",
            "label": "GLM + Qwen: MiMo-lock vs. none",
            "delta_pp_bootstrap_95ci": gc_ci,
            "wins": w_gc,
            "losses": l_gc,
            "paired_exact_binomial_p": gc_raw_p,
            "holm_adjusted_p": gc_raw_p,
            "holm_family": "exploratory_single_contrast",
            "is_hero": False,
        },
        {
            "id": "strict_vs_debate",
            "label": "Router-Strict vs. 3-fam. debate",
            "delta_pp_bootstrap_95ci": rc_by_name["Strict_vs_Debate"]["delta_pp_bootstrap_95ci"],
            "wins": rc_by_name["Strict_vs_Debate"]["wins"],
            "losses": rc_by_name["Strict_vs_Debate"]["losses"],
            "paired_exact_binomial_p": rc_by_name["Strict_vs_Debate"]["paired_exact_binomial_p"],
            "holm_adjusted_p": rc_by_name["Strict_vs_Debate"]["holm_adjusted_p"],
            "holm_family": "routing_m4",
            "is_hero": False,
        },
        {
            "id": "glm_qwen_none_vs_init",
            "label": "GLM + Qwen (none) vs. initial",
            "delta_pp_bootstrap_95ci": fac_by_key[("glm-5.3-flash", "qwen3.8-flash", "none")]["delta_pp_bootstrap_95ci"],
            "wins": fac_by_key[("glm-5.3-flash", "qwen3.8-flash", "none")]["fixed_wrong_to_right"],
            "losses": fac_by_key[("glm-5.3-flash", "qwen3.8-flash", "none")]["broken_right_to_wrong"],
            "paired_exact_binomial_p": fac_by_key[("glm-5.3-flash", "qwen3.8-flash", "none")]["paired_exact_binomial_p"],
            "holm_adjusted_p": fac_by_key[("glm-5.3-flash", "qwen3.8-flash", "none")]["holm_adjusted_p"],
            "holm_family": "factorial_m15",
            "is_hero": False,
        },
    ]

    all_cached = list(client._cache.values())
    trunc_records = [r for r in all_cached if r.get("stop_reason") == "max_tokens"]
    trunc_by_stage = {
        "generate_single_pass": sum(1 for r in trunc_records if r["role"] == "generate"),
        "generate_think_on": sum(1 for r in trunc_records if r["role"] == "generate_think_on"),
        "review": sum(1 for r in trunc_records if r["role"].startswith("review_of_")),
        "repair": sum(1 for r in trunc_records if r["role"].startswith("repair_")),
        "debate_judge": sum(1 for r in trunc_records if r["role"] == "debate_judge_3fam"),
        "details": [
            {
                "role": r["role"],
                "model": r["model"],
                "item_id": r["item_id"],
                "max_tokens": r["max_tokens"],
                "output_tokens": r["output_tokens"],
            }
            for r in sorted(trunc_records, key=lambda x: (x["role"], x["model"], x["item_id"]))
        ],
    }

    report = {
        "benchmark": "CrossVerify-Bench 24-Question Holdout Multi-Family & 3x2 Factorial Evaluation",
        "bank_sha256": BANK_HASH,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256_prefix": SYSTEM_HASH,
        "call_granularity": "1 question per /v1/messages call (zero cross-item batching)",
        "anchor_mode": args.anchor_model,
        "invalid_verdict_policy": args.invalid_policy,
        "methodological_disclosures": {
            "asymmetric_archived_anchor": (
                "In anchor_mode='archived', glm-5.3-flash used thinking-enabled mimo-v2.6-pro (21/24) "
                "as consensus anchor (locking 17/24 correct answers), whereas deepseek-flash and "
                "minimax-m3.1-flash used non-thinking qwen3.8-flash (0/24, locking 0-1 items). "
                "See symmetric_strong_anchor_ablation for uniform mimo-v2.6-pro anchoring across all 5 pairs."
            ),
            "routing_430_char_heuristic": (
                "HEURISTIC_CHAR_CUTOFF_STRICT=430 is a hand-specified prompt-length cutoff, not exported "
                "from Live-45 (which used 5-fold CV extract_prompt_features complexity quantiles). "
                "See strict_router_length_split for the short-prompt (<=430) vs long-prompt (>430) cost inversion."
            ),
            "invalid_protocol_handling": (
                "Under invalid_verdict_policy='keep_initial', malformed/truncated/empty reviewer outputs "
                "are classified as INVALID (retaining initial answer) rather than explicit REJECT."
            ),
        },
        "total_cached_calls": len(all_cached),
        "truncated_calls_max_tokens": len(trunc_records),
        "truncations_by_stage": trunc_by_stage,
        "single_pass_5_families": single_pass_summary,
        "thinking_enabled_vs_disabled_control": thinking_control_summary,
        "guardrail_x_critic_factorial": factorial_rows,
        "symmetric_strong_anchor_ablation": symmetric_strong_ablation,
        "zero_refit_routing_transfer": routing_summary,
        "strict_router_length_split": strict_split_summary,
        "routing_paired_contrasts": routing_contrasts,
        "paired_contrasts_panel": paired_contrasts_panel,
    }

    dest_dir = args.output_dir if args.output_dir is not None else OUT_DIR
    if not args.dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "benchmark.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print("\n=== Single-Pass Across 5 Model Families (24 Unbatched Holdout Questions) ===")
    for s in single_pass_summary:
        print(
            f"  {s['model']:20s} | {s['correct']:2d}/24 ({s['accuracy']*100:5.1f}%) | "
            f"MicroCheck={s['structural_microcheck_pass']:2d}/24 | Trunc={s['truncated_max_tokens']} | "
            f"Mean tok={s['mean_tokens']:6.1f}"
        )

    print(f"\n=== 15-Cell Guardrail x Critic Factorial (anchor={args.anchor_model}, invalid={args.invalid_policy}) ===")
    for r in factorial_rows:
        print(
            f"  {r['generator']:18s} x {r['critic']:14s} [{r['guardrail']:25s}] | "
            f"{r['correct_before']:2d}->{r['correct_after']:2d}/24 (fix={r['fixed_wrong_to_right']}, "
            f"brk={r['broken_right_to_wrong']}, p={r['paired_exact_binomial_p']:.4g}, holm={r['holm_adjusted_p']:.4g}) | "
            f"ExpRej={r['explicit_false_rejections_of_correct']:5s} Inv={r['invalid_protocol_reviews']:5s} | Tok={r['mean_tokens']:6.1f}"
        )

    print("\n=== Routing vs 3-Family Debate ===")
    for rt in routing_summary:
        print(
            f"  {rt['policy']:32s} | {rt['correct']:2d}/24 ({rt['accuracy']*100:5.1f}%) | "
            f"EarlyExit={rt['early_exit_accepted']:6s} | Mean tok={rt['mean_tokens']:6.1f}"
        )


if __name__ == "__main__":
    main()
