# CrossVerify-Bench

Reviewing a candidate answer with a second language-model call can correct initial mistakes or overwrite valid solutions. Whether multi-call review and routing outperform a single call also depends on how many reasoning tokens each call is allowed to spend. This repository evaluates single-pass generation, review–repair loops, three-family debate, and disagreement-gated routing across two empirical datasets and a parametric Markov accounting model.

## 1. Twenty-four unseen questions: internal reasoning versus multi-call review and routing

We froze 24 reference-verified integer-array problems across 12 task families (`data/fresh_holdout.json`, SHA-256 `a7598623...`) before collecting responses. Two separate experiments use this question bank.

### 1.1 Single-model effort control (`gpt-6.2-sol`)

Initial answers and reviews ran in fresh Codex CLI sessions with four questions per batch and zero tool calls (`results/fresh_holdout/`). Only an explicit rejection triggered a repair session.

| Generator and repair effort | Initial correct | After review | Fixed | Broken | Correct answers rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 23/24 | 24/24 | 1 | 0 | 0/23 |
| High | 24/24 | 24/24 | 0 | 0 | 0/24 |

In the low-effort run, review corrected item `F04` (`[12, 9, 1]` to `[12, 11, 3]`) without introducing regressions. The high-effort run started at 24/24 and remained unchanged across six review sessions. Replay locally with `python scripts/run_fresh_holdout.py` and `python scripts/run_fresh_holdout.py --high-effort`.

### 1.2 Unbatched five-family evaluation, reasoning-budget control, and 3 × 2 guardrail factorial

To test five model families without cross-item batching, `scripts/run_fresh_holdout_multifamily.py` executes one question per `/v1/messages` request and records `max_tokens`, `system_hash`, and `stop_reason` across 390 cached responses (`results/fresh_holdout_multifamily/traces.jsonl`). In the baseline protocol inherited from the 45-task study, `deepseek-flash` and `qwen3.8-flash` ran with internal thinking disabled (`thinking: disabled`), whereas `minimax-m3.1-flash`, `glm-5.3-flash`, and `mimo-v2.6-pro` ran with internal thinking enabled. A matched control then re-evaluated `deepseek-flash` and `qwen3.8-flash` on the same 24 prompts with thinking enabled (`max_tokens = 8192`).

| Model and reasoning setting | Correct (/24) | Accuracy | Structural check pass | `max_tokens` hits | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-flash` (`thinking` off) | 0/24 | 0.0% | 21/24 | 0 | 229 |
| `qwen3.8-flash` (`thinking` on) | 24/24 | 100.0% | 24/24 | 0 | 2,959 |
| `deepseek-flash` (`thinking` off) | 12/24 | 50.0% | 23/24 | 0 | 1,069 |
| `deepseek-flash` (`thinking` on) | 23/24 | 95.8% | 23/24 | 1 | 2,129 |
| `minimax-m3.1-flash` (`thinking` on) | 19/24 | 79.2% | 24/24 | 0 | 1,024 |
| `glm-5.3-flash` (`thinking` on) | 20/24 | 83.3% | 24/24 | 0 | 1,403 |
| `mimo-v2.6-pro` (`thinking` on) | 21/24 | 87.5% | 24/24 | 0 | 2,043 |

Disabling chain-of-thought tokens accounted for the entire apparent weakness of `qwen3.8-flash` (`0/24` to `24/24`, paired exact binomial Holm-adjusted $`p \lt 0.0001`$) and half of the errors of `deepseek-flash` (`12/24` to `23/24`, +45.8 percentage points, 95% paired bootstrap interval 24.9–66.7, Holm-adjusted $`p = 0.0034`$). When all five families are allowed internal reasoning, single-pass `deepseek-flash` (`23/24` at 2,129 tokens) and `qwen3.8-flash` (`24/24` at 2,959 tokens) match or exceed every multi-call review and routing configuration tested below at lower token cost.

![24-question holdout reasoning control, guardrail factorial, and paired contrasts](assets/fresh_holdout_multifamily_transfer.png)

Holding the baseline generator outputs fixed, a 3 × 2 factorial crossed three zero-oracle guardrail modes—no guardrail (`none`), prompt-derived structural check (`microcheck_only`, which never accesses `item["answer"]`), and structural check plus cross-family consensus lock (`microcheck_plus_consensus`)—with two critics (`qwen3.8-flash` no-think vs. `glm-5.3-flash`). Two-sided paired exact binomial *p*-values are Holm-adjusted across all 15 factorial cells.

| Generator × critic | Guardrail | Before → after (/24) | Fixed / broken | Correct rejected | Raw *p* | Holm *p* | Mean tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek-flash` (off) × `qwen3.8-flash` (off) | `none` | 12 → 21 | 10 / 1 | 11/12 | 0.0117 | 0.152 | 6,785 |
| `deepseek-flash` (off) × `glm-5.3-flash` | `none` | 12 → 23 | 12 / 1 | 3/12 | 0.0034 | 0.051 | 5,114 |
| `deepseek-flash` (off) × `glm-5.3-flash` | `microcheck_plus_consensus` | 12 → 21 | 10 / 1 | 3/12 | 0.0117 | 0.152 | 5,295 |
| `minimax-m3.1-flash` × `qwen3.8-flash` (off) | `none` | 19 → 22 | 4 / 1 | 16/19 | 0.3750 | 1.000 | 4,739 |
| `minimax-m3.1-flash` × `qwen3.8-flash` (off) | `microcheck_only` | 19 → 23 | 4 / 0 | 16/19 | 0.1250 | 0.750 | 4,739 |
| `minimax-m3.1-flash` × `glm-5.3-flash` | `none` / `microcheck_only` | 19 → 24 | 5 / 0 | 4/19 | 0.0625 | 0.563 | 3,229 |
| `glm-5.3-flash` × `qwen3.8-flash` (off) | `none` | 20 → 18 | 3 / 5 | 15/20 | 0.7266 | 1.000 | 5,553 |
| `glm-5.3-flash` × `qwen3.8-flash` (off) | `microcheck_only` | 20 → 18 | 3 / 5 | 15/20 | 0.7266 | 1.000 | 5,553 |
| `glm-5.3-flash` × `qwen3.8-flash` (off) | `microcheck_plus_consensus` | 20 → 22 | 3 / 1 | 3/20 | 0.6250 | 1.000 | 5,404 |

None of the 15 post-versus-pre accuracy differences survived Holm adjustment across the 15-test family at $`N = 24`$ (smallest Holm-adjusted $`p = 0.051`$ for `deepseek-flash × glm-5.3-flash`). On `glm-5.3-flash` paired with the non-thinking `qwen3.8-flash` critic, unguarded review rejected 15 of 20 initially correct answers and lowered the count from 20 to 18; adding the consensus lock reduced false rejections from 15/20 to 3/20 and raised the post-review count from 18 to 22 (+16.7 percentage points, 95% bootstrap interval 0.0–33.3), although the net change relative to 20/24 remained within sampling variation.

Applying the frozen 430-character routing threshold from the 45-task suite without refitting gave **23/24** (95.8%, 4,376 mean tokens, 8/8 early exits correct) for `ParetoRouter-Strict`, **20/24** (83.3%, 6,047 tokens) for three-family debate, and **19/24** (79.2%, 2,672 tokens) for `ParetoRouter-Eco`. Because the fast `qwen3.8-flash` (off) probe in `Eco` answered 0/24, the disagreement gate escalated 23/24 items to `glm-5.3-flash`; `Eco` therefore paid the fast-probe overhead without beating single-pass `glm-5.3-flash` (`20/24` at 1,403 tokens).

---

## 2. Archived 45-task suite

The earlier `CrossVerify-Live-45` archive (`results/live_llm_traces.jsonl`, 984 used responses out of 1,122 cached keys) evaluated 15 configurations across 45 tasks spanning `code_patch`, `scientific_symbolic`, and `evidence_crosscheck` (`15` easy, `15` medium, `15` hard). In this archive, `qwen3.8-flash` and `deepseek-flash` also ran with thinking disabled, and historical records did not store provider `stop_reason` fields.

| Configuration | Correct (/45) | Rejected when initially correct | Fixed / broken | Holm *p* vs. initial | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek` (off) + `Qwen` (off) | 22 → 37 | 12/22 | 16 / 1 | 0.0011 | 2,053 |
| `MiniMax` + `Qwen` (off) | 36 → 34 | 26/36 | 3 / 5 | 1.0000 | 3,729 |
| `GLM-5.3` + `Qwen` (off) | 44 → 43 | 36/44 | 0 / 1 | 1.0000 | 6,769 |
| `DeepSeek` (off) + microcheck & `GLM` | 22 → 42 | 0/22 | 20 / 0 | < 0.0001 | 2,000 |
| `MiniMax` + microcheck & `GLM` | 36 → 40 | 0/36 | 4 / 0 | 0.3750 | 2,669 |

Review substantially improved `DeepSeek` (off) under both critics (Holm-adjusted $`p \le 0.0011`$). For `MiniMax` and `GLM-5.3`, adding the non-thinking `Qwen` critic lowered endpoint counts by two and one items, respectively; neither decrease was statistically significant. On these 45 tasks, `ParetoRouter-Eco` (`43/45`, 1,560 tokens) and `ParetoRouter-Strict` (`45/45`, 2,446 tokens) used 68.5% and 50.7% fewer tokens than three-family debate (`43/45`, 4,958 tokens), using prompt-length thresholds calibrated via five-fold cross-validation within the same task families.

![Archived 45-task cost, accuracy, and difficulty breakdown](assets/live_llm_pareto_frontier.png)

![Archived 45-task reviewer error rates and before/after counts](assets/live_llm_verification_harm_audit.png)

---

## 3. Transition accounting and parametric simulation

Let $`p_0`$ denote initial accuracy, $`\alpha = \mathbb{P}(\text{reject} \mid C)`$ the false-rejection rate on correct candidates, $`\beta = \mathbb{P}(\text{accept} \mid I)`$ the false-acceptance rate on incorrect candidates, $`q_{I\to C}`$ the repair recovery probability, and $`q_{C\to I}`$ the probability that repair corrupts a falsely rejected valid answer. One round of review and conditional repair yields

```math
p_1 = p_0(1 - \alpha q_{C\to I}) + (1 - p_0)(1 - \beta) q_{I\to C}, \qquad \Delta p_1 = (1 - p_0)(1 - \beta) q_{I\to C} - p_0 \alpha q_{C\to I}.
```

Iterating $`T \gt 1`$ rounds without early stopping converges to $`p^{*} = v / (u + v)`$ with $`u = \alpha q_{C\to I}`$ and $`v = (1 - \beta) q_{I\to C}`$. Stopping upon the first acceptance follows the two-state open recurrence $`\mathbf{s}_t = Q^t [p_0,\, 1 - p_0]^\top`$ implemented in [`crossverify/markov_theory.py`](crossverify/markov_theory.py).

To check these closed-form recurrences numerically across multiple rounds ($`T \in \{1, 2, 3\}`$), `scripts/run_benchmark.py` runs a synthetic parametric simulator (`CalibratedReplayBackend`, 180 programmatic tasks × 28 configurations × 100 random seeds). Simulated accuracies agree with the analytical formulas within 0.18 percentage points in 60,000-trial rollouts and 0.42 percentage points across the 180-task synthetic grid (`results/crossverify_pareto_benchmark.json`). These synthetic runs verify the probability algebra under prescribed transition parameters and do not measure language-model behavior.

![Analytical phase boundary and multi-round stopping recurrences](assets/verifier_phase_diagram.png)

---

## 4. Reproducibility

```bash
pip install -e ".[dev]"
pytest -q

# Replay the 24-question multi-family & reasoning-control traces offline
python scripts/run_fresh_holdout_multifamily.py --offline

# Replay the 24-question single-model effort control
python scripts/run_fresh_holdout.py
python scripts/run_fresh_holdout.py --high-effort

# Replay the archived 45-task benchmark and regenerate all 600-DPI figures
python scripts/run_live_llm_benchmark.py --offline
python scripts/generate_live_figures.py
python scripts/generate_figures.py
```

## References

1. Avizienis, A., & Chen, L. (1977). On the implementation of N-version programming for software fault-tolerance during execution. *Proceedings of COMPSAC*, 149–155.
2. Knight, J. C., & Leveson, N. G. (1986). An experimental evaluation of the assumption of independence in multiversion programming. *IEEE Transactions on Software Engineering*, SE-12(1), 96–109.
3. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
4. McKeeman, W. M. (1998). Differential testing for software. *Digital Technical Journal*, 10(1), 100–107.

## License

MIT License (`LICENSE`).
