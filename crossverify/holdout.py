"""Reusable Holdout-24 problem bank, zero-oracle microcheck, verdict parsers, and cached runners.

Moving these core evaluation utilities into the ``crossverify`` package decouples tests and
downstream consumers from the top-level ``scripts/`` directory while keeping script entrypoints
thin and reproducible.
"""

from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import permutations, product
import json
from math import comb
import math
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from crossverify.live_suite import extract_clean_json
from crossverify.topologies import LiveAnthropicMessagesBackend, parse_structured_review_verdict

BANK_HASH = "a7598623646ff8012801ee4db2d3e65f675be802ba7686ac4d7344afb28b2e3c"
PROMPT_VERSION = "holdout_mf_v1"
SYSTEM_PROMPT = (
    "You are a precise algorithmic and mathematical reasoning engine. "
    "Work solely from the supplied prompt and return ONLY the requested valid JSON object or array."
)
SYSTEM_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]

DEFAULT_LIVE_SYSTEM_PROMPT = (
    "You are a precise scientific and algorithmic reasoning engine. "
    "Follow all output schema constraints strictly and output ONLY the requested Python function or raw JSON."
)


def stable_hash(value: Any) -> str:
    """Deterministic SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def is_right(answer: Any, key: List[int]) -> bool:
    """Return True iff ``answer`` is a list of strict Python ints (no bools) equal to ``key``."""
    return isinstance(answer, list) and all(type(x) is int for x in answer) and answer == key


def verdict_from_batch_entry(value: Any) -> str:
    """Extract batched single-model holdout verdict (``'ACCEPT'``, ``'REJECT'``, or ``'INVALID'``)."""
    if isinstance(value, dict) and value.get("verdict") in ("ACCEPT", "REJECT"):
        return str(value["verdict"])
    return "INVALID"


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
    """Parse reviewer output into ``(verdict, reason)`` where ``verdict`` is ``ACCEPT``/``REJECT``/``INVALID``.

    Requires a valid JSON object containing the ``'verdict'`` key (via brace-stack / ``raw_decode``
    parsing) so empty responses, truncated outputs, bare arrays, or nested non-verdict JSON objects
    are cleanly separated as ``'INVALID'`` protocol failures rather than miscounted as ``'REJECT'``.
    """
    return parse_structured_review_verdict(raw)


def parse_live_verdict(raw_txt: str) -> Tuple[str, str]:
    """Parse Live-45 reviewer output into ``('ACCEPT' | 'REJECT' | 'INVALID', critique)``.

    Uses ``extract_clean_json(..., required_keys=('verdict',))`` so nested candidate JSON objects
    inside malformed review responses cannot shadow the review verdict, and malformed responses are
    cleanly tagged ``'INVALID'`` rather than conflated with explicit ``'REJECT'``.
    """
    return parse_structured_review_verdict(raw_txt)


def holdout_zero_oracle_microcheck(item: Dict[str, Any], raw_or_arr: Any) -> Tuple[bool, str]:
    """100% Zero-Oracle Structural & Prompt-Invariant Guardrail (``item['answer']`` is NEVER read!).

    Checks ONLY structural properties explicitly stated in ``item['prompt']`` and ``item['family']``:
    schema (``list[int]``), output arity, reduced fraction (``gcd == 1``), valid ID ranges,
    permutation invariants, and self-verifying objective sum on ``record_link``.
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


# ---------------------------------------------------------------------------
# Frozen 24-Question Holdout Bank Builder
# ---------------------------------------------------------------------------


def _reduced(value: Fraction) -> List[int]:
    return [value.numerator, value.denominator]


def build_fresh_holdout_bank() -> List[Dict[str, Any]]:
    """Construct the exact frozen 24-question holdout bank (SHA-256 ``BANK_HASH``)."""
    tasks: List[Dict[str, Any]] = []

    def add(domain: str, family: str, text: str, answer: List[int]) -> None:
        tasks.append(
            dict(
                id=f"F{len(tasks) + 1:02d}",
                domain=domain,
                family=family,
                prompt=text + " Return just the requested JSON array of integers.",
                answer=answer,
            )
        )

    # --- Algorithm cases (8) ---
    for cap, refs in [
        (3, [4, 2, 3, 2, 5, 4, 4, 3, 2, 6, 5, 4, 6, 3, 2, 3, 6]),
        (4, [3, 6, 2, 1, 2, 4, 6, 5, 3, 6, 1, 7, 1, 2, 4, 4, 5, 3, 1, 7, 2]),
    ]:
        cache: Dict[int, Tuple[int, int]] = {}
        misses = 0
        for i, item in enumerate(refs):
            if item not in cache:
                misses += 1
                if len(cache) == cap:
                    del cache[min(cache, key=cache.__getitem__)]
                cache[item] = (0, i)
            cache[item] = (cache[item][0] + 1, i)
        add(
            "algorithm",
            "lfu",
            f"An empty capacity-{cap} cache serves pages {refs}, left to right. A miss inserts with frequency 1, a hit increments frequency, and either sets its last-use time to now. Before inserting into a full cache evict the resident with lowest frequency, breaking ties by least recent use. Reinserted pages start at 1. Give [miss count, resident IDs in ascending order ...].",
            [misses] + sorted(cache),
        )

    for n, step in [(11, 4), (13, 6)]:
        ring = list(range(1, n + 1))
        pos = 0
        gone = []
        k = step
        while len(ring) > 1:
            pos = (pos + k - 1) % len(ring)
            gone.append(ring.pop(pos))
            k = 1 + (gone[-1] % 5)
        add(
            "algorithm",
            "variable_josephus",
            f"Players 1 through {n} sit clockwise. Start at player 1, count them as 1, and remove the player counted as {step}. Starting at the removed player's clockwise successor, count that successor as 1 and remove the player at count 1+(previously removed ID modulo 5). Repeat this rule until one remains. Give [third removed ID, seventh removed ID, last remaining ID].",
            [gone[2], gone[6], ring[0]],
        )

    for weights in [[4, 7, 2, 6, 3, 5], [5, 2, 5, 3, 2, 7, 4]]:

        @lru_cache(None)
        def merge(i: int, j: int, _w: Tuple[int, ...] = tuple(weights)) -> Tuple[int, int]:
            if i == j:
                return 0, 1
            candidates = []
            for k in range(i, j):
                a, b = merge(i, k, _w)
                c, d = merge(k + 1, j, _w)
                candidates.append((a + c + sum(_w[i : j + 1]), b * d))
            best = min(cost for cost, _ in candidates)
            return best, sum(count for cost, count in candidates if cost == best)

        add(
            "algorithm",
            "alphabetic_merge",
            f"Leaves have ordered weights {weights}. Pick a full ordered binary parenthesization preserving that leaf order. Its cost sums the total descendant leaf weight at every internal node. Count different parenthesizations, not execution orders. Give [minimum cost, number of parenthesizations achieving it].",
            list(merge(0, len(weights) - 1)),
        )

    for residents, hospitals in [
        ([[1, 2, 3], [1, 3, 2], [2, 1], [3, 2, 1]], [[3, 2, 4, 1], [4, 1, 3, 2], [1, 3, 4, 2]]),
        ([[2, 1], [2, 3, 1], [3, 1, 2], [3, 2, 1]], [[2, 1, 4, 3], [4, 2, 1, 3], [1, 3, 2, 4]]),
    ]:
        pending = list(range(1, 5))
        choices = [x[:] for x in residents]
        held: Dict[int, int] = {}
        while pending:
            i = pending.pop(0)
            if not choices[i - 1]:
                continue
            h = choices[i - 1].pop(0)
            old = held.get(h)
            if old is None or hospitals[h - 1].index(i) < hospitals[h - 1].index(old):
                held[h] = i
                if old is not None:
                    pending.append(old)
            else:
                pending.append(i)
        add(
            "algorithm",
            "deferred_acceptance",
            f"Four residents, IDs 1 to 4, propose to hospitals in preference order {residents}, one list per resident. Hospital preference lists for hospitals 1 through 3 are {hospitals}. Each hospital keeps its most preferred proposer so far, capacity one. Rejected residents continue down their lists. Return the final hospital for residents 1,2,3,4, using zero if unmatched.",
            [next((h for h, x in held.items() if x == i), 0) for i in range(1, 5)],
        )

    # --- Quantitative cases (8) ---
    for vals, weights in [
        ([7, 1, 5, 4, 2, 8], [2, 1, 2, 3, 1, 2]),
        ([6, 2, 8, 1, 5, 3, 7], [1, 3, 2, 2, 1, 3, 2]),
    ]:
        blocks: List[Tuple[int, int, int]] = []
        for v, w in zip(vals, weights):
            blocks.append((v * w, w, 1))
            while len(blocks) > 1 and Fraction(*blocks[-2][:2]) >= Fraction(*blocks[-1][:2]):
                b = blocks.pop()
                a = blocks.pop()
                blocks.append((a[0] + b[0], a[1] + b[1], a[2] + b[2]))
        total = sum((Fraction(a, b) * c for a, b, c in blocks), Fraction(0))
        add(
            "quantitative",
            "isotonic_fit",
            f"Given response values {vals} with positive weights {weights}, fit nondecreasing values z_i by minimizing sum_i w_i(z_i-y_i)^2. Count distinct fitted levels; take the UNweighted sum of all fitted z_i. Give [number of levels, numerator of the sum, denominator] with the fraction reduced.",
            [len(blocks)] + _reduced(total),
        )

    for start, top, steps in [(2, 5, 7), (3, 6, 8)]:
        dist: Dict[int, Fraction] = {start: Fraction(1)}
        for t in range(1, steps + 1):
            p = Fraction(1 if t % 2 else 2, 3)
            nxt: Dict[int, Fraction] = Counter()  # type: ignore[assignment]
            for x, w in dist.items():
                if x in (0, top):
                    nxt[x] = nxt.get(x, Fraction(0)) + w
                else:
                    nxt[x + 1] = nxt.get(x + 1, Fraction(0)) + w * p
                    nxt[x - 1] = nxt.get(x - 1, Fraction(0)) + w * (1 - p)
            dist = nxt
        add(
            "quantitative",
            "alternating_walk",
            f"A particle starts at {start} on lattice sites 0..{top}. At each odd-numbered step it moves +1 with probability 1/3, and at each even step with probability 2/3; otherwise it moves -1. Endpoints are absorbing. After exactly {steps} steps, give the probability it is at {top} as [reduced numerator, denominator].",
            _reduced(dist.get(top, Fraction(0))),
        )

    for obs in [[1, 0, 1, 1, 0, 0, 1], [0, 1, 1, 0, 1, 0, 0, 1]]:

        def score(states: Tuple[int, ...], _obs: List[int] = obs) -> int:
            num = (6, 4)[states[0]]
            for j, (z, o) in enumerate(zip(states, _obs)):
                if j:
                    num *= ((8, 2), (3, 7))[states[j - 1]][z]
                num *= ((8, 2), (2, 8))[z][o]
            return num

        path = max(product(range(2), repeat=len(obs)), key=score)
        add(
            "quantitative",
            "viterbi",
            f"Two states 0 and 1 have initial probabilities (0.6,0.4), transition rows ((0.8,0.2),(0.3,0.7)), and emission rows for values (0,1) of ((0.8,0.2),(0.2,0.8)). Emit the first observation in the initial state. Observations are {obs}. Return the single maximum-joint-probability state path, earliest lexicographic path on a tie.",
            list(path),
        )

    for bag1, bag2, n in [((4, 6), (2, 5), 3), ((3, 4), (5, 6), 4)]:

        def positive(bag: Tuple[int, int], _n: int = n) -> Fraction:
            good, bad = bag
            none = Fraction(comb(bad, _n), comb(good + bad, _n))
            return none * Fraction(1, 10) + (1 - none) * Fraction(4, 5)

        post = positive(bag1) / (positive(bag1) + positive(bag2))
        add(
            "quantitative",
            "pooled_bayes",
            f"Choose urn A or B by a fair coin. A contains {bag1[0]} marked and {bag1[1]} plain balls; B contains {bag2[0]} marked and {bag2[1]} plain. Draw {n} balls without replacement; one pooled detector returns positive with probability 4/5 when any draw is marked and 1/10 otherwise. Given a positive report, give P(urn A) as [reduced numerator, denominator].",
            _reduced(post),
        )

    # --- Records cases (8) ---
    for ballots in [
        [(4, [1, 2]), (4, [2, 4, 3]), (3, [3, 1]), (2, [4, 3]), (2, [4, 2]), (1, [3])],
        [(5, [1, 4]), (4, [2, 1]), (4, [3, 2]), (3, [4, 3]), (2, [4]), (1, [2, 3])],
    ]:
        live = set(range(1, 5))
        out = []
        while len(live) > 1:
            counts: Counter[int] = Counter()
            for w, prefs in ballots:
                candidate = next((x for x in prefs if x in live), None)
                if candidate is not None:
                    counts[candidate] += w
            loser = min(live, key=lambda x: (counts[x], -x))
            out.append(loser)
            live.remove(loser)
        add(
            "records",
            "transfer_ballots",
            f"A ballot group (multiplicity, preference list) votes for its first remaining preference. Groups: {ballots}. Candidates are 1..4. Exhausted ballots contribute nothing. In each round eliminate the fewest-vote candidate, breaking equal-lowest ties by eliminating the HIGHEST ID. Continue to one survivor even if someone has a majority. Give [first eliminated, second eliminated, third eliminated, survivor].",
            out + sorted(live),
        )

    for rows, queries in [
        (
            [(1, 1, 4, 12), (2, 3, 5, 19), (3, 1, 9, 9), (4, 6, 8, 26), (5, 4, 11, 21)],
            [(2, 3), (3, 7), (2, 10), (5, 12), (7, 12)],
        ),
        (
            [
                (1, 2, 2, 14),
                (2, 4, 6, 17),
                (3, 2, 7, 11),
                (4, 5, 10, 25),
                (5, 4, 9, 16),
                (6, 7, 11, 30),
            ],
            [(1, 12), (4, 8), (4, 10), (6, 7), (7, 10)],
        ),
    ]:
        answer = []
        for valid, known in queries:
            eligible = [r for r in rows if r[1] <= valid and r[2] <= known]
            answer.append(max(eligible, key=lambda r: (r[1], r[2]))[3] if eligible else -1)
        add(
            "records",
            "bitemporal_asof",
            f"A price version is (row ID, effective date, published date, price). Versions: {rows}. A query (valid day, knowledge day) considers effective dates at most valid day and published dates at most knowledge day; among eligible rows choose greatest effective date, then latest publication. Return one price per query in order, -1 if none. Queries: {queries}.",
            answer,
        )

    for events in [
        [
            (1, "P", 5),
            (2, "R", 1),
            (2, "P", 7),
            (3, "R", 1),
            (4, "P", 9),
            (5, "R", 7),
            (7, "P", 8),
            (8, "R", 4),
        ],
        [
            (1, "R", 2),
            (2, "P", 11),
            (3, "P", 6),
            (4, "R", 2),
            (5, "R", 2),
            (1, "P", 9),
            (6, "P", 4),
            (7, "R", 3),
            (8, "R", 6),
        ],
    ]:
        seen = set()
        active: Dict[int, int] = {}
        successes = 0
        for eid, kind, v in events:
            if eid in seen:
                continue
            seen.add(eid)
            if kind == "P":
                active[eid] = v
            elif v in active:
                active.pop(v)
                successes += 1
        add(
            "records",
            "idempotent_ledger",
            f"Process these events in arrival order: {events}. Each triple is (event ID, kind, value). Mark each first-seen event ID seen even if its operation fails, and ignore later duplicate IDs. P creates a payment of that amount; R reverses the still-active payment whose event ID equals value, doing nothing if unavailable. Return [total active amount, number of active payments, number of successful reversals].",
            [sum(active.values()), len(active), successes],
        )

    for table in [
        [[9, 5, 1, 7], [7, 2, 6, 1], [6, 5, 4, 3], [8, 1, 5, 4]],
        [[8, 3, 7, 6, 5], [4, 7, 2, 5, 7], [7, 8, 5, 1, 5], [6, 4, 8, 2, 7], [6, 8, 3, 5, 3]],
    ]:
        n_dim = len(table)
        perms = list(permutations(range(n_dim)))
        scores = [sum(table[i][j] for i, j in enumerate(p)) for p in perms]
        best = max(scores)
        winners = [p for p, v in zip(perms, scores) if v == best]
        add(
            "records",
            "record_link",
            f"Match each row to a distinct column using similarity weights {table}. Indices start at 1. Maximize total weight; if several assignments tie use the lexicographically smallest sequence of column IDs in row order. Give [maximum total, count of maximizing assignments, chosen columns in row order ...].",
            [best, len(winners)] + [j + 1 for j in winners[0]],
        )

    return tasks


# ---------------------------------------------------------------------------
# Thread-Safe, In-Flight-Deduplicated Cached Trace Runners
# ---------------------------------------------------------------------------


class CachedLiveRunner:
    """Thread-safe live API runner with in-flight deduplication and versioned cache keys.

    New calls hash ``max_tokens`` and ``system_prompt`` into the cache key (v2); offline
    replay transparently falls back to legacy v1 keys present in archived JSONL traces.
    """

    def __init__(self, client: Optional[LiveAnthropicMessagesBackend], trace_path: Path) -> None:
        self.client = client
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inflight: Dict[str, threading.Event] = {}
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.used_keys: set[str] = set()
        if self.trace_path.exists():
            for line in self.trace_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["call_key"]] = rec

    @staticmethod
    def _make_key(
        model: str,
        disable_thinking: bool,
        temperature: float,
        slot: int,
        role: str,
        task_id: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        if max_tokens is None and system_prompt is None:
            raw = f"{model}|nt={int(disable_thinking)}|t={temperature:.2f}|s={slot}|{role}|{task_id}|{prompt}"
        else:
            sys_h = hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()[:16]
            raw = (
                f"v2|sys={sys_h}|mt={max_tokens}|{model}|nt={int(disable_thinking)}|"
                f"t={temperature:.2f}|s={slot}|{role}|{task_id}|{prompt}"
            )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def invoke(
        self,
        *,
        task_id: str,
        role: str,
        model: str,
        prompt: str,
        disable_thinking: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 16384,
        slot: int = 0,
        system_prompt: str = DEFAULT_LIVE_SYSTEM_PROMPT,
    ) -> Dict[str, Any]:
        key_v2 = self._make_key(
            model,
            disable_thinking,
            temperature,
            slot,
            role,
            task_id,
            prompt,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
        key_legacy = self._make_key(
            model, disable_thinking, temperature, slot, role, task_id, prompt
        )
        while True:
            wait_evt: Optional[threading.Event] = None
            with self._lock:
                if key_v2 in self._cache:
                    self.used_keys.add(key_v2)
                    return self._cache[key_v2]
                if key_legacy in self._cache:
                    self.used_keys.add(key_legacy)
                    return self._cache[key_legacy]
                if key_v2 in self._inflight:
                    wait_evt = self._inflight[key_v2]
                else:
                    if self.client is None:
                        raise RuntimeError(
                            f"Cache miss for ({model}, role={role}, task={task_id}). "
                            "Set CROSSVERIFY_API_KEY and CROSSVERIFY_BASE_URL to issue new live API calls."
                        )
                    my_evt = threading.Event()
                    self._inflight[key_v2] = my_evt
            if wait_evt is not None:
                wait_evt.wait()
                continue
            break

        try:
            res = self.client.call_messages(
                model=model,
                user_prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                disable_thinking=disable_thinking,
            )
            sys_h = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]
            record = {
                "call_key": key_v2,
                "task_id": task_id,
                "role": role,
                "model": model,
                "thinking_disabled": disable_thinking,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "system_hash": sys_h,
                "stop_reason": res.get("stop_reason", "end_turn"),
                "slot": slot,
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "total_tokens": res["total_tokens"],
                "latency_ms": res["latency_ms"],
                "text": res["text"],
            }
            with self._lock:
                self._cache[key_v2] = record
                self.used_keys.add(key_v2)
                with self.trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record
        finally:
            with self._lock:
                evt = self._inflight.pop(key_v2, None)
                if evt is not None:
                    evt.set()


class HoldoutLiveClient:
    """Thread-safe ``/v1/messages`` client with SSE streaming, in-flight dedup, and ``stop_reason``."""

    def __init__(self, api_key: str, base_url: str, trace_path: Path, offline: bool = False) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.trace_path = trace_path
        self.offline = offline
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inflight: Dict[str, threading.Event] = {}
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._by_triple: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._backend: Optional[LiveAnthropicMessagesBackend] = (
            LiveAnthropicMessagesBackend(
                api_key=api_key, base_url=base_url, timeout=180.0, max_retries=5
            )
            if (api_key and not offline)
            else None
        )
        if self.trace_path.exists():
            for ln in self.trace_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    self._cache[rec["call_key"]] = rec
                    self._by_triple[(rec["model"], rec["role"], rec["item_id"])] = rec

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

    def lookup_archived_triple(
        self, model: str, role: str, item_id: str
    ) -> Optional[Dict[str, Any]]:
        """Look up a unique archived ``(model, role, item_id)`` trace during offline replay."""
        with self._lock:
            return self._by_triple.get((model, role, item_id))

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
        while True:
            wait_evt: Optional[threading.Event] = None
            with self._lock:
                hit = self._cache.get(ck)
                if hit is not None:
                    return hit
                if ck in self._inflight:
                    wait_evt = self._inflight[ck]
                else:
                    if self.offline or self._backend is None:
                        raise RuntimeError(
                            f"Offline cache miss for ({model}, role={role}, item={item_id}). "
                            "Provide CROSSVERIFY_API_KEY and CROSSVERIFY_BASE_URL without --offline."
                        )
                    my_evt = threading.Event()
                    self._inflight[ck] = my_evt
            if wait_evt is not None:
                wait_evt.wait()
                continue
            break

        max_tok = max_tok_override if max_tok_override is not None else self._max_tok_for(model)
        nt = (
            disable_thinking_override
            if disable_thinking_override is not None
            else self._disable_thinking_for(model)
        )
        try:
            res = self._backend.call_messages(
                model=model,
                user_prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=max_tok,
                disable_thinking=bool(nt),
                stream=True,
            )
            rec = {
                "call_key": ck,
                "prompt_version": PROMPT_VERSION,
                "system_hash": SYSTEM_HASH,
                "item_id": item_id,
                "role": role,
                "model": model,
                "thinking_disabled": bool(nt),
                "max_tokens": max_tok,
                "stop_reason": res.get("stop_reason", "end_turn"),
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "total_tokens": res["total_tokens"],
                "latency_ms": res["latency_ms"],
                "text": res["text"],
            }
            with self._lock:
                self._cache[ck] = rec
                self._by_triple[(model, role, item_id)] = rec
                with self.trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec
        finally:
            with self._lock:
                evt = self._inflight.pop(ck, None)
                if evt is not None:
                    evt.set()
