"""Evaluate all 5 live LLM families, 2x3 Guardrail x Critic factorials, and Zero-Refit Routing on the frozen 24-question holdout.

Resolves four methodological questions left open by the archived 45-task study while keeping
`data/fresh_holdout.json` (`BANK_HASH = a7598623646ff8012801ee4db2d3e65f675be802ba7686ac4d7344afb28b2e3c`)
and `results/fresh_holdout/` completely untouched:

1. **Unbatched 1-Question-Per-Call Multi-Family Evaluation (`N = 24`)**:
   Evaluates `deepseek-flash`, `qwen3.8-flash`, `minimax-m3.1-flash`, `mimo-v2.6-pro`, and
   `glm-5.3-flash` via `/v1/messages` with explicit `max_tokens`, `system_hash`, and provider
   `stop_reason` (`end_turn` vs `max_tokens`) persisted in `results/fresh_holdout_multifamily/traces.jsonl`.
2. **Unconfounded 3x2 Guardrail x Critic Factorial**:
   Crosses Guardrail Mode (`none`, `microcheck_only`, `microcheck_plus_consensus_lock`) with
   Critic Family (`qwen3.8-flash`, `glm-5.3-flash`) on both `deepseek-flash` and
   `minimax-m3.1-flash` (plus `glm-5.3-flash + qwen3.8-flash`), isolating the exact separate
   contribution of the zero-oracle structural guardrail vs. critic strength.
3. **Zero-Refit Out-of-Suite Routing Transfer**:
   Evaluates `ParetoRouter-Eco` and `ParetoRouter-Strict` on all 24 unseen problem instances
   with zero threshold refitting against `3-Family Debate DAG` (`deepseek + minimax + mimo -> glm`).

Replay 100% offline with `--offline` (`python scripts/run_fresh_holdout_multifamily.py --offline`).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

socket.setdefaulttimeout(180.0)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BANK_PATH = ROOT / "data" / "fresh_holdout.json"
BANK_HASH = "a7598623646ff8012801ee4db2d3e65f675be802ba7686ac4d7344afb28b2e3c"
OUT_DIR = ROOT / "results" / "fresh_holdout_multifamily"
TRACE_PATH = OUT_DIR / "traces.jsonl"
REPORT_PATH = OUT_DIR / "benchmark.json"

PROMPT_VERSION = "holdout_mf_v1"
SYSTEM_PROMPT = (
    "You are a precise algorithmic and mathematical reasoning engine. "
    "Work solely from the supplied prompt and return ONLY the requested valid JSON object or array."
)
SYSTEM_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]

MODELS_5 = [
    "deepseek-flash",
    "qwen3.8-flash",
    "minimax-m3.1-flash",
    "mimo-v2.6-pro",
    "glm-5.3-flash",
]


def stable_bank_hash(items: Any) -> str:
    return hashlib.sha256(
        json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def parse_int_array(raw: str) -> Optional[List[int]]:
    """Extract a valid JSON array of strict Python integers (excluding booleans) from model text."""
    txt = (raw or "").strip()
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced[::-1] + [txt]
    for cand in candidates:
        c = cand.strip()
        try:
            val = json.loads(c)
            if isinstance(val, list) and all(type(x) is int for x in val):
                return val
            if isinstance(val, dict) and isinstance(val.get("answer"), list):
                arr = val["answer"]
                if all(type(x) is int for x in arr):
                    return arr
        except Exception:
            pass
        # Fallback: find last [...] bracketed integer list
        matches = re.findall(r"\[\s*-?\d+(?:\s*,\s*-?\d+)*\s*\]", c)
        if matches:
            try:
                arr = json.loads(matches[-1])
                if isinstance(arr, list) and all(type(x) is int for x in arr):
                    return arr
            except Exception:
                continue
    return None


def parse_review_verdict(raw: str) -> Tuple[str, str]:
    """Return `(verdict, reason)` where verdict is `'ACCEPT'`, `'REJECT'`, or `'INVALID'`."""
    txt = (raw or "").strip()
    fenced = re.findall(r"```(?:json)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    for cand in fenced[::-1] + [txt]:
        c = cand.strip()
        for sub in ([c] + ([c[c.find("{") : c.rfind("}") + 1]] if 0 <= c.find("{") < c.rfind("}") else [])):
            try:
                obj = json.loads(sub)
                if isinstance(obj, dict) and obj.get("verdict") in ("ACCEPT", "REJECT"):
                    return str(obj["verdict"]), str(obj.get("reason") or "")
            except Exception:
                continue
    up = txt.upper()
    if '"ACCEPT"' in up and '"REJECT"' not in up:
        return "ACCEPT", txt[:200]
    if '"REJECT"' in up and '"ACCEPT"' not in up:
        return "REJECT", txt[:200]
    return "INVALID", txt[:200]


def holdout_zero_oracle_microcheck(item: Dict[str, Any], raw_or_arr: Any) -> Tuple[bool, str]:
    """100% Zero-Oracle Structural & Prompt-Invariant Guardrail (`item['answer']` is NEVER read!).

    Checks ONLY structural properties explicitly stated in `item['prompt']` and `item['family']`:
    schema (`list[int]`), output arity, reduced fraction (`gcd == 1`), valid ID ranges, permutation
    invariants, and self-verifying objective sum on `record_link`.
    """
    arr = raw_or_arr if isinstance(raw_or_arr, list) else parse_int_array(str(raw_or_arr))
    if arr is None or not all(type(x) is int for x in arr):
        return False, "not_valid_json_int_array"

    fam = item["family"]
    prompt = item["prompt"]

    if fam == "lfu":
        m_cap = re.search(r"capacity-(\d+)", prompt)
        cap = int(m_cap.group(1)) if m_cap else 3
        if len(arr) != 1 + cap:
            return False, f"expected_len_{1 + cap}_got_{len(arr)}"
        if arr[0] < cap:
            return False, "miss_count_below_capacity"
        residents = arr[1:]
        if residents != sorted(residents) or len(set(residents)) != len(residents):
            return False, "resident_ids_must_be_strictly_ascending"
    elif fam == "variable_josephus":
        m_n = re.search(r"Players 1 through (\d+)", prompt)
        n_pl = int(m_n.group(1)) if m_n else 13
        if len(arr) != 3:
            return False, f"expected_len_3_got_{len(arr)}"
        if len(set(arr)) != 3 or any(x < 1 or x > n_pl for x in arr):
            return False, "josephus_ids_must_be_3_distinct_players_in_1..N"
    elif fam == "alphabetic_merge":
        if len(arr) != 2 or arr[0] <= 0 or arr[1] < 1:
            return False, "alphabetic_merge_requires_[positive_cost,positive_count]"
    elif fam == "deferred_acceptance":
        if len(arr) != 4 or any(x < 0 or x > 3 for x in arr):
            return False, "deferred_acceptance_requires_4_ints_in_0..3"
        nonzero = [x for x in arr if x > 0]
        if len(nonzero) != len(set(nonzero)):
            return False, "capacity_one_hospitals_cannot_match_multiple_residents"
    elif fam == "isotonic_fit":
        if len(arr) != 3 or arr[0] < 1 or arr[2] < 1:
            return False, "isotonic_fit_requires_[levels>=1,num,den>=1]"
        if math.gcd(abs(arr[1]), arr[2]) != 1:
            return False, "fraction_not_reduced_to_lowest_terms"
    elif fam in ("alternating_walk", "pooled_bayes"):
        if len(arr) != 2 or arr[1] < 1 or arr[0] < 0 or arr[0] > arr[1]:
            return False, "probability_fraction_requires_0<=num<=den_and_den>=1"
        if math.gcd(arr[0], arr[1]) != 1:
            return False, "probability_fraction_not_reduced"
    elif fam == "viterbi":
        m_obs = re.search(r"Observations are (\[[0-9,\s]+\])", prompt)
        obs = ast.literal_eval(m_obs.group(1)) if m_obs else []
        if len(arr) != len(obs) or any(x not in (0, 1) for x in arr):
            return False, f"viterbi_requires_{len(obs)}_binary_states"
    elif fam == "transfer_ballots":
        if sorted(arr) != [1, 2, 3, 4]:
            return False, "transfer_ballots_requires_permutation_of_1..4"
    elif fam == "bitemporal_asof":
        m_q = re.search(r"Queries:\s*(\[\([^\]]+\)\])", prompt)
        qs = ast.literal_eval(m_q.group(1)) if m_q else [0] * 5
        m_v = re.search(r"Versions:\s*(\[\([^\]]+\)\])", prompt)
        vers = ast.literal_eval(m_v.group(1)) if m_v else []
        allowed_prices = {-1} | {int(v[3]) for v in vers}
        if len(arr) != len(qs) or any(x not in allowed_prices for x in arr):
            return False, "bitemporal_asof_length_or_price_membership_invalid"
    elif fam == "idempotent_ledger":
        if len(arr) != 3 or any(x < 0 for x in arr):
            return False, "idempotent_ledger_requires_3_nonnegative_ints"
        if arr[1] == 0 and arr[0] != 0:
            return False, "zero_active_payments_must_have_zero_active_amount"
    elif fam == "record_link":
        m_w = re.search(r"weights\s*(\[\[.*?\]\])", prompt)
        w_mat = ast.literal_eval(m_w.group(1)) if m_w else []
        m_dim = len(w_mat)
        if len(arr) != 2 + m_dim or arr[1] < 1:
            return False, f"record_link_requires_{2 + m_dim}_ints"
        cols = arr[2:]
        if sorted(cols) != list(range(1, m_dim + 1)):
            return False, "chosen_columns_must_be_permutation_of_1..M"
        claimed_sum = sum(int(w_mat[r][cols[r] - 1]) for r in range(m_dim))
        if claimed_sum != arr[0]:
            return False, f"reported_total_{arr[0]}_disagrees_with_assignment_weight_{claimed_sum}"

    return True, "ok"


class HoldoutLiveClient:
    """Thread-safe `/v1/messages` client recording `max_tokens`, `system_hash`, and `stop_reason`."""

    def __init__(self, api_key: str, base_url: str, trace_path: Path, offline: bool = False) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.trace_path = trace_path
        self.offline = offline
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.trace_path.exists():
            for ln in self.trace_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    self._cache[rec["call_key"]] = rec

    @staticmethod
    def _max_tok_for(model: str) -> int:
        if model in ("deepseek-flash", "qwen3.8-flash"):
            return 4096
        return 8192

    @staticmethod
    def _disable_thinking_for(model: str) -> bool:
        return model in ("deepseek-flash", "qwen3.8-flash")

    @classmethod
    def make_key(
        cls,
        model: str,
        role: str,
        item_id: str,
        prompt: str,
        disable_thinking_override: Optional[bool] = None,
        max_tok_override: Optional[int] = None,
    ) -> str:
        max_tok = max_tok_override if max_tok_override is not None else cls._max_tok_for(model)
        nt = int(
            disable_thinking_override
            if disable_thinking_override is not None
            else cls._disable_thinking_for(model)
        )
        raw = f"{PROMPT_VERSION}|sys={SYSTEM_HASH}|m={model}|nt={nt}|mt={max_tok}|r={role}|id={item_id}|{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def invoke(
        self,
        model: str,
        role: str,
        item_id: str,
        prompt: str,
        disable_thinking_override: Optional[bool] = None,
        max_tok_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        ck = self.make_key(
            model,
            role,
            item_id,
            prompt,
            disable_thinking_override=disable_thinking_override,
            max_tok_override=max_tok_override,
        )
        with self._lock:
            hit = self._cache.get(ck)
        if hit is not None:
            return hit
        if self.offline or not self.api_key:
            raise RuntimeError(
                f"Offline cache miss for ({model}, role={role}, item={item_id}). "
                "Provide CROSSVERIFY_API_KEY and CROSSVERIFY_BASE_URL without --offline."
            )

        url = (
            f"{self.base_url}/messages"
            if self.base_url.endswith("/v1")
            else f"{self.base_url}/v1/messages"
        )
        max_tok = max_tok_override if max_tok_override is not None else self._max_tok_for(model)
        nt = (
            disable_thinking_override
            if disable_thinking_override is not None
            else self._disable_thinking_for(model)
        )
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tok,
            "temperature": 0.0,
            "stream": True,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
        if nt:
            payload["thinking"] = {"type": "disabled"}

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-key": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "anthropic-version": "2023-06-01",
            "User-Agent": "CrossVerifyHoldoutMF/1.0",
        }

        last_err: Optional[Exception] = None
        for attempt in range(5):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(
                    url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
                )
                text_parts: List[str] = []
                in_tok = 0
                out_tok = 0
                stop_reason = "end_turn"
                raw_lines: List[str] = []
                with urllib.request.urlopen(req, timeout=180.0) as resp:
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" not in ctype:
                        body = json.loads(resp.read().decode("utf-8"))
                        text_parts.append(
                            "".join(
                                b.get("text", "")
                                for b in body.get("content", [])
                                if b.get("type") == "text"
                            )
                        )
                        usage = body.get("usage", {})
                        in_tok = int(usage.get("input_tokens", 0))
                        out_tok = int(usage.get("output_tokens", 0))
                        stop_reason = str(body.get("stop_reason") or "end_turn")
                    else:
                        for raw_ln in resp:
                            ln = raw_ln.decode("utf-8", errors="replace").strip()
                            if not ln.startswith("data:"):
                                continue
                            data_str = ln[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            raw_lines.append(data_str)
                            ev = json.loads(data_str)
                            etype = ev.get("type", "")
                            if etype == "message_start":
                                u = (ev.get("message") or {}).get("usage") or {}
                                in_tok = max(in_tok, int(u.get("input_tokens", 0)))
                                out_tok = max(out_tok, int(u.get("output_tokens", 0)))
                            elif etype == "content_block_delta":
                                delta = ev.get("delta") or {}
                                if delta.get("type") == "text_delta":
                                    text_parts.append(delta.get("text", ""))
                            elif etype == "message_delta":
                                d = ev.get("delta") or {}
                                if d.get("stop_reason"):
                                    stop_reason = str(d["stop_reason"])
                                u = ev.get("usage") or {}
                                in_tok = max(in_tok, int(u.get("input_tokens", in_tok)))
                                out_tok = max(out_tok, int(u.get("output_tokens", out_tok)))
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                text = "".join(text_parts).strip()
                rec = {
                    "call_key": ck,
                    "prompt_version": PROMPT_VERSION,
                    "system_hash": SYSTEM_HASH,
                    "item_id": item_id,
                    "role": role,
                    "model": model,
                    "thinking_disabled": bool(nt),
                    "max_tokens": max_tok,
                    "stop_reason": stop_reason,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": max(1, in_tok + out_tok),
                    "latency_ms": lat_ms,
                    "text": text,
                }
                with self._lock:
                    self._cache[ck] = rec
                    with self.trace_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return rec
            except Exception as exc:
                last_err = exc
                print(f"    [retry {attempt + 1}/5] ({model}, {role}, {item_id}): {type(exc).__name__}: {exc}", flush=True)
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Failed live call ({model}, {role}, {item_id}): {last_err}")


def _gen_prompt(item: Dict[str, Any]) -> str:
    return (
        f"Question ({item['id']}):\n{item['prompt']}\n\n"
        "Output ONLY the final JSON array of integers (e.g. [1, 2, 3]), with no prose."
    )


def _rev_prompt(item: Dict[str, Any], cand_str: str, micro_note: str = "") -> str:
    extra = f"\nDeterministic schema check note: {micro_note}\n" if micro_note else ""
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
    lines = [f"Question ({item['id']}):\n{item['prompt']}\n", "Candidate Solutions from 3 Independent Models:"]
    for idx, (m_name, ans_s, ok_m, reason_m) in enumerate(cands, start=1):
        lines.append(f"  Candidate {idx} ({m_name}): {ans_s}  [structural_check={ok_m}: {reason_m}]")
    lines.append(
        "\nVerify the underlying mathematics and output ONLY the exact final JSON array of integers."
    )
    return "\n".join(lines)


def exact_binomial_two_sided_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def holm_adjust(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    order = sorted(range(m), key=lambda i: p_vals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p_vals[idx] * (m - rank)))
        adj[idx] = round(running, 6)
    return adj


def paired_bootstrap_pp(vec_a: List[int], vec_b: List[int], seed: int = 2026) -> Tuple[float, float, float]:
    import numpy as np

    diff = (np.asarray(vec_a, dtype=float) - np.asarray(vec_b, dtype=float)) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    means = diff[idx].mean(axis=1)
    return (
        round(float(diff.mean()), 2),
        round(float(np.percentile(means, 2.5)), 2),
        round(float(np.percentile(means, 97.5)), 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true", help="Score strictly from saved traces without API calls.")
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
    # Step 2: Collect / Replay Reviews across (Gen x Critic) pairs
    #   Generators: deepseek-flash, minimax-m3.1-flash (both critics: qwen3.8-flash, glm-5.3-flash)
    #               + glm-5.3-flash reviewed by qwen3.8-flash (high-p0 harm probe!)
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
                _rev_prompt(item, cand_s),
            ): (g_mod, c_mod, item["id"])
            for g_mod, c_mod, item, cand_s in rev_jobs
        }
        for i_done, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
            rev_records[fut_map[fut]] = fut.result()
            if not args.offline and (i_done % 24 == 0 or i_done == len(rev_jobs)):
                print(f"  [Step 2] {i_done}/{len(rev_jobs)} critic calls done", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Collect / Replay Conditional Repairs (both LLM-critique repairs AND microcheck-fail repairs)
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
            if verd != "ACCEPT":
                g_rec = gen_records[(g_mod, iid)]
                arr0 = parse_int_array(g_rec["text"])
                cand_s = json.dumps(arr0) if arr0 is not None else g_rec["text"][:240]
                crit_msg = reason if reason else rv["text"][:300]
                rep_jobs_llm.append((g_mod, c_mod, item, cand_s, crit_msg))

    # Also collect 3-family Debate Judge calls (on items where the 3 proposers do not all agree!)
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
            ex.submit(
                client.invoke,
                g_mod,
                f"repair_from_{c_mod}",
                item["id"],
                _rep_prompt(item, cs, crit),
            ): (g_mod, c_mod, item["id"])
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
    for m in MODELS_5:
        correct = 0
        micro_pass = 0
        toks = []
        trunc = 0
        by_dom = {"algorithm": 0, "quantitative": 0, "records": 0}
        for item in bank:
            rec = gen_records[(m, item["id"])]
            arr = parse_int_array(rec["text"])
            ok_m, _ = holdout_zero_oracle_microcheck(item, arr if arr is not None else rec["text"])
            is_c = arr == item["answer"]
            correct += int(is_c)
            micro_pass += int(ok_m)
            if is_c:
                by_dom[item["domain"]] += 1
            toks.append(rec["total_tokens"])
            trunc += int(rec["stop_reason"] == "max_tokens")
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
    # Step 5: Score Full 3 x 2 Guardrail x Critic Factorial
    #   Guardrail modes:
    #     - "none": Critic always reviews initial answer; if rejected, accept repair unconditionally.
    #     - "microcheck_only": Pre-filter invalid schema/invariant (0 critic tokens) + revert repair if
    #       repair violates zero-oracle structural microcheck.
    #     - "microcheck_plus_consensus": Same + if initial answer passes microcheck AND agrees identically
    #       with an independent fast cross-family check (`qwen3.8-flash` for deepseek/glm, or `deepseek-flash`
    #       / `mimo-v2.6-pro` for minimax), lock the consensus-verified answer without risking false-reject corruption.
    # ------------------------------------------------------------------
    factorial_rows = []
    for g_mod, c_mod in gen_critic_pairs:
        anchor_mod = "mimo-v2.6-pro" if g_mod in ("qwen3.8-flash", "glm-5.3-flash") else "qwen3.8-flash"
        for guard_mode in ("none", "microcheck_only", "microcheck_plus_consensus"):
            # Skip redundant consensus mode when critic == anchor_mod and guard_mode == consensus? Keep all 3 for full grid!
            c_before = c_after = fixed = broken = false_rej = init_c_total = init_i_total = 0
            false_acc = 0
            tok_list = []
            verdict_parse_ok = 0
            verdict_calls = 0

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
                    # Caught deterministically by zero-oracle structural guardrail (0 critic tokens!)
                    rep_m = rep_micro_records[(g_mod, iid)]
                    tot_tok += rep_m["total_tokens"]
                    arr_final = parse_int_array(rep_m["text"])
                elif guard_mode == "microcheck_plus_consensus":
                    anc_rec = gen_records[(anchor_mod, iid)]
                    tot_tok += anc_rec["total_tokens"]
                    arr_anc = parse_int_array(anc_rec["text"])
                    ok_anc, _ = holdout_zero_oracle_microcheck(item, arr_anc if arr_anc is not None else anc_rec["text"])
                    if ok0 and ok_anc and arr0 == arr_anc:
                        # Zero-oracle cross-family consensus + structural invariant lock!
                        arr_final = arr0
                    else:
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
                        else:
                            if was_c:
                                false_rej += 1
                            rep_l = rep_llm_records[(g_mod, c_mod, iid)]
                            tot_tok += rep_l["total_tokens"]
                            arr_rep = parse_int_array(rep_l["text"])
                            ok_rep, _ = holdout_zero_oracle_microcheck(
                                item, arr_rep if arr_rep is not None else rep_l["text"]
                            )
                            arr_final = arr_rep if ok_rep else arr0
                else:
                    # "none" or "microcheck_only" when ok0 == True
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
                    else:
                        if was_c:
                            false_rej += 1
                        rep_l = rep_llm_records[(g_mod, c_mod, iid)]
                        tot_tok += rep_l["total_tokens"]
                        arr_rep = parse_int_array(rep_l["text"])
                        if guard_mode == "microcheck_only":
                            ok_rep, _ = holdout_zero_oracle_microcheck(
                                item, arr_rep if arr_rep is not None else rep_l["text"]
                            )
                            arr_final = arr_rep if ok_rep else arr0
                        else:
                            arr_final = arr_rep

                now_c = arr_final == item["answer"]
                c_after += int(now_c)
                if (not was_c) and now_c:
                    fixed += 1
                elif was_c and (not now_c):
                    broken += 1
                tok_list.append(tot_tok)

            factorial_rows.append(
                {
                    "generator": g_mod,
                    "critic": c_mod,
                    "guardrail": guard_mode,
                    "correct_before": c_before,
                    "correct_after": c_after,
                    "delta_correct": c_after - c_before,
                    "accuracy_before": round(c_before / len(bank), 4),
                    "accuracy_after": round(c_after / len(bank), 4),
                    "fixed_wrong_to_right": fixed,
                    "broken_right_to_wrong": broken,
                    "paired_exact_binomial_p": exact_binomial_two_sided_p(fixed, broken),
                    "false_rejections_of_correct": f"{false_rej}/{init_c_total}",
                    "alpha_hat": round(false_rej / max(1, init_c_total), 4),
                    "beta_hat": round(false_acc / max(1, init_i_total), 4),
                    "valid_verdict_json": f"{verdict_parse_ok}/{verdict_calls}",
                    "mean_tokens": round(sum(tok_list) / len(tok_list), 1),
                }
            )

    # Holm adjustment across all 15 factorial post-vs-pre paired exact binomial tests
    fac_p_adj = holm_adjust([r["paired_exact_binomial_p"] for r in factorial_rows])
    for r, padj in zip(factorial_rows, fac_p_adj):
        r["holm_adjusted_p"] = padj

    # Matched thinking-enabled vs disabled control summary (unconfounding reasoning budget vs family)
    thinking_control_summary = []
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
        wins = sum(1 for u, v in zip(off_vec, on_vec) if v == 1 and u == 0)
        losses = sum(1 for u, v in zip(off_vec, on_vec) if v == 0 and u == 1)
        d_pp, ci_lo, ci_hi = paired_bootstrap_pp(on_vec, off_vec)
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
    # Step 6: Score Zero-Refit Out-of-Suite Routing Policies vs 3-Family Debate DAG
    #   Prompt complexity threshold frozen from CrossVerify-Live-45 (char length <= 430 -> Eco fast gate;
    #   zero parameter tuning on F01..F24!)
    # ------------------------------------------------------------------
    FROZEN_CHAR_CUTOFF_STRICT = 430
    policy_item_correct: Dict[str, List[int]] = {}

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
                # Fast cross-family gate: deepseek-flash + qwen3.8-flash; if microcheck + exact consensus -> exit!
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
                # Frozen prompt-length gate from Live-45: short prompts try fast consensus first;
                # complex prompts or disagreements escalate to GLM + MiMo majority/microcheck vote.
                if len(item["prompt"]) <= FROZEN_CHAR_CUTOFF_STRICT:
                    r1 = gen_records[("qwen3.8-flash", iid)]
                    r2 = gen_records[("minimax-m3.1-flash", iid)]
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
                        r_glm = gen_records[("glm-5.3-flash", iid)]
                        r_mimo = gen_records[("mimo-v2.6-pro", iid)]
                        t_cost += r_glm["total_tokens"] + r_mimo["total_tokens"]
                        cands = []
                        for rx in (r_glm, r_mimo, r2, r1):
                            ax = parse_int_array(rx["text"])
                            okx, _ = holdout_zero_oracle_microcheck(item, ax if ax is not None else rx["text"])
                            if ax is not None and okx:
                                cands.append(tuple(ax))
                        # Majority vote with GLM priority on tie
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
                        early_exits += 1
                        early_exit_correct += int(ans == item["answer"])
                    else:
                        r_mm = gen_records[("minimax-m3.1-flash", iid)]
                        t_cost += r_mm["total_tokens"]
                        a_mm = parse_int_array(r_mm["text"])
                        ok_mm, _ = holdout_zero_oracle_microcheck(item, a_mm if a_mm is not None else r_mm["text"])
                        cands = [tuple(a) for a, ok in ((a_g, ok_g), (a_m, ok_m), (a_mm, ok_mm)) if a is not None and ok]
                        ans = list(max(dict.fromkeys(cands), key=cands.count)) if cands else a_g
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
    glm_vec = [int(parse_int_array(gen_records[("glm-5.3-flash", it["id"])]["text"]) == it["answer"]) for it in bank]
    mimo_vec = [int(parse_int_array(gen_records[("mimo-v2.6-pro", it["id"])]["text"]) == it["answer"]) for it in bank]
    routing_contrasts = []
    for cname, va, vb in [
        ("Strict_vs_Debate", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], policy_item_correct["S4_Debate_3Family"]),
        ("Strict_vs_GLM", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], glm_vec),
        ("Strict_vs_MiMo", policy_item_correct["S5_ParetoRouter_Strict_ZeroRefit"], mimo_vec),
        ("Eco_vs_GLM", policy_item_correct["S5_ParetoRouter_Eco_ZeroRefit"], glm_vec),
    ]:
        w = sum(1 for u, v in zip(va, vb) if u == 1 and v == 0)
        l = sum(1 for u, v in zip(va, vb) if u == 0 and v == 1)
        d_pp, clo, chi = paired_bootstrap_pp(va, vb)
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

    all_cached = list(client._cache.values())
    trunc_total = sum(1 for r in all_cached if r.get("stop_reason") == "max_tokens")

    report = {
        "benchmark": "CrossVerify-Bench 24-Question Holdout Multi-Family & 3x2 Factorial Evaluation",
        "bank_sha256": BANK_HASH,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256_prefix": SYSTEM_HASH,
        "call_granularity": "1 question per /v1/messages call (zero cross-item batching)",
        "total_cached_calls": len(all_cached),
        "truncated_calls_max_tokens": trunc_total,
        "single_pass_5_families": single_pass_summary,
        "thinking_enabled_vs_disabled_control": thinking_control_summary,
        "guardrail_x_critic_factorial": factorial_rows,
        "zero_refit_routing_transfer": routing_summary,
        "routing_paired_contrasts": routing_contrasts,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Single-Pass Across 5 Model Families (24 Unbatched Holdout Questions) ===")
    for s in single_pass_summary:
        print(
            f"  {s['model']:20s} | {s['correct']:2d}/24 ({s['accuracy']*100:5.1f}%) | "
            f"MicroCheck={s['structural_microcheck_pass']:2d}/24 | Trunc={s['truncated_max_tokens']} | "
            f"Mean tok={s['mean_tokens']:6.1f}"
        )

    print("\n=== 3x2 Guardrail x Critic Factorial ===")
    for r in factorial_rows:
        print(
            f"  {r['generator']:18s} x {r['critic']:14s} [{r['guardrail']:25s}] | "
            f"{r['correct_before']:2d}->{r['correct_after']:2d}/24 (fix={r['fixed_wrong_to_right']}, brk={r['broken_right_to_wrong']}, p={r['paired_exact_binomial_p']:.4f}) | "
            f"FalseRej={r['false_rejections_of_correct']:5s} | Tok={r['mean_tokens']:6.1f}"
        )

    print("\n=== Zero-Refit Out-of-Suite Routing vs 3-Family Debate ===")
    for rt in routing_summary:
        print(
            f"  {rt['policy']:32s} | {rt['correct']:2d}/24 ({rt['accuracy']*100:5.1f}%) | "
            f"EarlyExit={rt['early_exit_accepted']:6s} | Mean tok={rt['mean_tokens']:6.1f}"
        )


if __name__ == "__main__":
    main()
