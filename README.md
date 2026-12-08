# CrossVerify-Bench

Reviewing a candidate answer with a second language-model call can correct initial mistakes or overwrite valid solutions. Whether multi-call review and routing outperform a single call also depends on how many reasoning tokens each call is allowed to spend and how protocol failures (empty, malformed, or truncated reviewer outputs) are handled. This repository evaluates single-pass generation, review–repair loops, three-family debate, and disagreement-gated routing across two empirical datasets and a parametric Markov accounting model.

## 1. Twenty-four unseen questions: internal reasoning versus multi-call review and routing

We froze 24 reference-verified integer-array problems across 12 task families (`data/fresh_holdout.json`, SHA-256 `a7598623...`) before collecting responses. Two separate experiments use this question bank.

### 1.1 Single-model effort control (`gpt-6.2-sol`)

Initial answers and reviews ran in fresh Codex CLI sessions with four questions per batch and zero tool calls (`results/fresh_holdout/`). Only an explicit `REJECT` triggered a repair session; `ACCEPT` and `INVALID` retained the initial answer.

| Generator and repair effort | Initial correct | After review | Fixed | Broken | Correct answers rejected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low | 23/24 | 24/24 | 1 | 0 | 0/23 |
| High | 24/24 | 24/24 | 0 | 0 | 0/24 |

In the low-effort run, review corrected item `F04` (`[12, 9, 1]` to `[12, 11, 3]`) without introducing regressions. The high-effort run started at 24/24 and remained unchanged across six review sessions. Replay locally with `python scripts/run_fresh_holdout.py` and `python scripts/run_fresh_holdout.py --high-effort` (add `--dry-run` to inspect without writing files).

### 1.2 Unbatched five-family evaluation, reasoning-budget control, and 15-cell guardrail × critic factorial

To test five model families without cross-item batching, `scripts/run_fresh_holdout_multifamily.py` executes one question per `/v1/messages` request and records `max_tokens`, `system_hash`, and `stop_reason` across 390 cached responses (`results/fresh_holdout_multifamily/traces.jsonl`). Across all 390 cached calls, **9 calls hit `max_tokens`**: **0** in baseline single-pass generation, **1** in thinking-enabled generation (`deepseek-flash` `F24`), **6** in review calls (`qwen3.8-flash` on `deepseek` `F13`/`F24`, `minimax` `F05`/`F13`/`F24`, and `glm` `F24`), and **2** in repair calls (`deepseek-flash` `repair_microcheck` `F23` and `repair_from_qwen3.8-flash` `F06`).

In the baseline protocol inherited from the 45-task study, `deepseek-flash` and `qwen3.8-flash` ran with internal thinking disabled (`thinking: disabled`), whereas `minimax-m3.1-flash`, `glm-5.3-flash`, and `mimo-v2.6-pro` ran with internal thinking enabled. A matched control then re-evaluated `deepseek-flash` and `qwen3.8-flash` on the same 24 prompts with thinking enabled (`max_tokens = 8192`).

| Model and reasoning setting | Correct (/24) | Accuracy | Structural check pass | `max_tokens` hits | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen3.8-flash` (`thinking` off) | 0/24 | 0.0% | 21/24 | 0 | 228.7 |
| `qwen3.8-flash` (`thinking` on) | 24/24 | 100.0% | 24/24 | 0 | 2,958.8 |
| `deepseek-flash` (`thinking` off) | 12/24 | 50.0% | 23/24 | 0 | 1,068.8 |
| `deepseek-flash` (`thinking` on) | 23/24 | 95.8% | 23/24 | 1 | 2,129.1 |
| `minimax-m3.1-flash` (`thinking` on) | 19/24 | 79.2% | 24/24 | 0 | 1,024.1 |
| `glm-5.3-flash` (`thinking` on) | 20/24 | 83.3% | 24/24 | 0 | 1,402.5 |
| `mimo-v2.6-pro` (`thinking` on) | 21/24 | 87.5% | 24/24 | 0 | 2,042.8 |

Disabling chain-of-thought tokens accounted for the entire apparent weakness of `qwen3.8-flash` (`0/24` to `24/24`, +100.0 percentage points, exact two-sided paired binomial $p = 1.19 \times 10^{-7}$, Holm-adjusted $p = 2.38 \times 10^{-7}$) and nearly all errors of `deepseek-flash` (`12/24` to `23/24`, +45.83 percentage points, 95% paired bootstrap CI `[24.90, 66.67]`, Holm-adjusted $p = 0.0034$). When all five families are allowed internal reasoning, single-pass `deepseek-flash` (`23/24` at 2,129.1 tokens) and `qwen3.8-flash` (`24/24` at 2,958.8 tokens) match or exceed every multi-call review and routing configuration tested below at lower token cost.

![24-question holdout reasoning control, guardrail factorial, and paired contrasts](assets/fresh_holdout_multifamily_transfer.png)

Holding the baseline generator outputs fixed, 5 `(generator, critic)` pairs were crossed with 3 zero-oracle guardrail modes (15 cells total; `glm-5.3-flash` was paired only with `qwen3.8-flash`, not self-reviewed): no guardrail (`none`), prompt-derived structural check (`microcheck_only`, which never accesses `item["answer"]`), and structural check plus cross-family consensus lock (`microcheck_plus_consensus`). To keep review semantics consistent with Section 1.1, strict JSON verdict parsing separates explicit `REJECT` verdicts from malformed, empty, or truncated `INVALID` protocol outputs; under the default `--invalid-policy keep_initial`, `INVALID` reviews retain the initial answer and are reported separately rather than counted toward false rejections $\hat{\alpha}$. Two-sided paired exact binomial *p*-values are Holm-adjusted across all 15 factorial cells.

> **Methodological disclosure — asymmetric consensus anchor in the archived Holdout-24 design:** In the archived `--anchor-model archived` configuration below, `microcheck_plus_consensus` used **thinking-enabled `mimo-v2.6-pro`** (single-pass accuracy `21/24`, 2,042.8 tokens) as the anchor for `glm-5.3-flash` (locking 17/24 answers: 17 correct, 0 wrong), whereas `deepseek-flash` and `minimax-m3.1-flash` used **non-thinking `qwen3.8-flash`** (single-pass accuracy `0/24`, 228.7 tokens; locking 1/24 on `deepseek`—a shared wrong answer on `F18`—and 0/24 on `minimax`). Because all five single-pass traces are cached, `benchmark.json` also includes an unconfounded offline `symmetric_strong_anchor_ablation` using `mimo-v2.6-pro` uniformly across all 5 pairs (and future runs can pass `--anchor-model mimo-v2.6-pro`).

| Generator × critic | Guardrail | Anchor (locks C/W) | Before → after (/24) | Fixed / broken | Explicit false rej. | Invalid protocol | Raw *p* | Holm *p* | Mean tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek-flash` (off) × `qwen3.8-flash` (off) | `none` | — | 12 → 16 | 5 / 1 | 6/12 | 11/24 | 0.2188 | 1.0000 | 4,011.5 |
| `deepseek-flash` (off) × `qwen3.8-flash` (off) | `microcheck_only` | — | 12 → 16 | 5 / 1 | 6/12 | 11/23 | 0.2188 | 1.0000 | 4,179.7 |
| `deepseek-flash` (off) × `qwen3.8-flash` (off) | `microcheck_plus_consensus` | `qwen3.8-flash` (0/1) | 12 → 15 | 4 / 1 | 6/12 | 11/22 | 0.3750 | 1.0000 | 4,259.7 |
| `deepseek-flash` (off) × `glm-5.3-flash` | `none` | — | 12 → 22 | 11 / 1 | 3/12 | 1/24 | 0.0063 | 0.0952 | 4,856.8 |
| `deepseek-flash` (off) × `glm-5.3-flash` | `microcheck_only` | — | 12 → 21 | 10 / 1 | 3/12 | 1/23 | 0.0117 | 0.1641 | 4,865.6 |
| `deepseek-flash` (off) × `glm-5.3-flash` | `microcheck_plus_consensus` | `qwen3.8-flash` (0/1) | 12 → 20 | 9 / 1 | 3/12 | 1/22 | 0.0215 | 0.2793 | 5,038.4 |
| `minimax-m3.1-flash` × `qwen3.8-flash` (off) | `none` | — | 19 → 22 | 3 / 0 | 8/19 | 11/24 | 0.2500 | 1.0000 | 3,780.8 |
| `minimax-m3.1-flash` × `qwen3.8-flash` (off) | `microcheck_only` | — | 19 → 22 | 3 / 0 | 8/19 | 11/24 | 0.2500 | 1.0000 | 3,780.8 |
| `minimax-m3.1-flash` × `qwen3.8-flash` (off) | `microcheck_plus_consensus` | `qwen3.8-flash` (0/0) | 19 → 22 | 3 / 0 | 8/19 | 11/24 | 0.2500 | 1.0000 | 4,009.5 |
| `minimax-m3.1-flash` × `glm-5.3-flash` | `none` | — | 19 → 24 | 5 / 0 | 3/19 | 1/24 | 0.0625 | 0.7500 | 3,194.5 |
| `minimax-m3.1-flash` × `glm-5.3-flash` | `microcheck_only` | — | 19 → 24 | 5 / 0 | 3/19 | 1/24 | 0.0625 | 0.7500 | 3,194.5 |
| `minimax-m3.1-flash` × `glm-5.3-flash` | `microcheck_plus_consensus` | `qwen3.8-flash` (0/0) | 19 → 24 | 5 / 0 | 3/19 | 1/24 | 0.0625 | 0.7500 | 3,423.2 |
| `glm-5.3-flash` × `qwen3.8-flash` (off) | `none` | — | 20 → 20 | 3 / 3 | 10/20 | 6/24 | 1.0000 | 1.0000 | 4,796.2 |
| `glm-5.3-flash` × `qwen3.8-flash` (off) | `microcheck_only` | — | 20 → 20 | 3 / 3 | 10/20 | 6/24 | 1.0000 | 1.0000 | 4,796.2 |
| `glm-5.3-flash` × `qwen3.8-flash` | `microcheck_plus_consensus` | `mimo-v2.6-pro` (17/0) | 20 → 22 | 3 / 1 | 3/20 | 1/7 | 0.6250 | 1.0000 | 5,071.1 |

None of the 15 post-versus-pre accuracy differences survived Holm adjustment across the 15-test family at $N = 24$ (smallest Holm-adjusted $p = 0.0952$ for `deepseek-flash × glm-5.3-flash [none]`, +41.67 pp, 95% bootstrap CI `[20.83, 62.50]`). Under strict JSON verdict parsing with fail-safe `INVALID` retention, unguarded `glm-5.3-flash × qwen3.8-flash (off)` had 10/20 explicit false rejections plus 6/24 `INVALID` protocol outputs (5 on initially correct answers) and ended at `20/24` (+3 / -3); adding the `mimo-v2.6-pro` consensus lock cut explicit false rejections from 10/20 to 3/20 and raised the post-review count from 20 to 22 (+8.33 pp, 95% bootstrap CI `[0.00, 20.83]`, exploratory exact binomial $p = 0.500$). In the unconfounded offline `symmetric_strong_anchor_ablation` (using `mimo-v2.6-pro` uniformly across all 5 pairs), consensus locking locks 11/24 (11 correct, 0 wrong) on `deepseek-flash` (`12 → 17` with Qwen critic, `12 → 22` with GLM critic, 0/12 explicit false rejections), 16/24 (16 correct, 0 wrong) on `minimax-m3.1-flash` (`19 → 22` with Qwen, `19 → 24` with GLM, 0–1/19 explicit false rejections), and 17/24 (17 correct, 0 wrong) on `glm-5.3-flash` (`20 → 22`, 3/20 explicit false rejections)—confirming that strong-anchor consensus locking drives the reduction in false rejections rather than a weak anchor.

> **Methodological disclosure — 430-character routing heuristic and short-prompt cost inversion:** On Holdout-24, `S5_ParetoRouter_Strict_ZeroRefit` achieved **23/24** (95.8%, 4,376.2 mean tokens, 8/8 early exits correct) versus **20/24** (83.3%, 6,047.2 tokens) for three-family debate and **19/24** (79.2%, 2,672.0 tokens, 0/1 early exits correct) for `S5_ParetoRouter_Eco_ZeroRefit`. However, the `HEURISTIC_CHAR_CUTOFF_STRICT = 430` character threshold in `S5_ParetoRouter_Strict_ZeroRefit` is a **hand-specified prompt-length heuristic**—not exported from Live-45 (which calibrated 5-fold CV `extract_prompt_features` complexity quantiles `0.65 / 0.80 / 0.88`), and `ParetoRouter-Eco` does not use the 430-char threshold at all. Decomposing `Strict` by the 430-char split reveals a **3.7× short-prompt cost inversion**:
> - **Short prompts (`len <= 430`, 14 items)**: probed `qwen3.8-flash` (off, 0/24) + `minimax-m3.1-flash` first, achieved **0/14 early exits**, escalated all 14 items to 4 models (`13/14` correct), and averaged **6,291.6 tokens** (more expensive than 3-family Debate at 6,047.2 tokens).
> - **Long prompts (`len > 430`, 10 items)**: skipped `qwen3.8-flash` (off) and went directly to `glm-5.3-flash + mimo-v2.6-pro`, achieving **8/10 early exits (8/8 correct)**, **10/10** final accuracy, and only **1,694.5 mean tokens**.
>
> Similarly, because `qwen3.8-flash` (off) in `Eco` answered 0/24, the disagreement gate escalated 23/24 items to `glm-5.3-flash`; `Eco` therefore paid fast-probe overhead without beating single-pass `glm-5.3-flash` (`20/24` at 1,402.5 tokens).

---

## 2. Archived 45-task suite

The earlier `CrossVerify-Live-45` archive (`results/live_llm_traces.jsonl`, 968 unique calls used out of 1,122 cached keys; 154 unused historical keys retained for provenance) evaluated 15 configurations across 45 tasks spanning `code_patch`, `scientific_symbolic`, and `evidence_crosscheck` (`15` easy, `15` medium, `15` hard). In this archive, `qwen3.8-flash` and `deepseek-flash` also ran with thinking disabled, historical records did not store provider `stop_reason` fields, and archived review prompts used a verdict-first JSON schema (`{"verdict": ..., "critique": ...}`)—under which non-thinking `qwen3.8-flash` occasionally emitted an initial `"verdict": "REJECT"` before deriving `"ACCEPT"` inside its critique prose (a `--reasoning-first` option is available for new live collections).

Using strict JSON verdict extraction (`extract_clean_json(..., required_keys=("verdict",))`) with fail-safe retention on malformed `INVALID` outputs (203/219 extractable structured verdicts: 91 explicit `ACCEPT`, 112 explicit `REJECT`, and 16 `INVALID` protocol outputs—3 on `DeepSeek + Qwen`, 3 on `MiniMax + Qwen`, and 8 on `GLM-5.3 + Qwen` initially correct items, plus 2 on `DeepSeek + Qwen` initially wrong items):

| Configuration | Correct (/45) | Explicit false rej. | Invalid protocol (on C) | Fixed / broken | Holm *p* vs. initial | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek` (off) + `Qwen` (off) | 22 → 35 | 9/22 | 5 (3) | 14 / 1 | 0.0039 | 1,882.9 |
| `MiniMax` + `Qwen` (off) | 36 → 34 | 23/36 | 3 (3) | 3 / 5 | 1.0000 | 3,410.6 |
| `GLM-5.3` + `Qwen` (off) | 44 → 43 | 28/44 | 8 (8) | 0 / 1 | 1.0000 | 6,040.4 |
| `DeepSeek` (off) + microcheck & `GLM` | 22 → 42 | 0/22 | 0 (0) | 20 / 0 | < 0.0001 | 1,999.6 |
| `MiniMax` + microcheck & `GLM` | 36 → 40 | 0/36 | 0 (0) | 4 / 0 | 0.3750 | 2,669.2 |

Review substantially improved `DeepSeek` (off) under both critics (Holm-adjusted $p = 0.0039$ with Qwen, $p = 9.54 \times 10^{-6}$ with microcheck + GLM). For `MiniMax` and `GLM-5.3`, adding the non-thinking `Qwen` critic lowered endpoint counts by two and one items, respectively; neither decrease was statistically significant. On these 45 tasks, `ParetoRouter-Eco` (`43/45`, 1,559.7 tokens) and `ParetoRouter-Strict` (`45/45`, 2,446.0 tokens, Tier-3 disagreement short-circuit rate `0.75` = 9/12 Tier-3 items) used **68.5%** and **50.7%** fewer tokens than three-family debate (`43/45`, 4,958.2 tokens), using prompt-complexity quantiles calibrated via five-fold out-of-fold cross-validation within the same task families.

![Archived 45-task cost, accuracy, and difficulty breakdown](assets/live_llm_pareto_frontier.png)

![Archived 45-task reviewer error rates and before/after counts](assets/live_llm_verification_harm_audit.png)

### Model Sub-Version Comparison Across Empirical Suites

| Family | Live-45 (`results/live_llm_traces.jsonl`) | Holdout-24 (`results/fresh_holdout_multifamily/traces.jsonl`) |
| --- | --- | --- |
| Qwen | `qwen3.8-flash` (thinking off) | `qwen3.8-flash` (thinking off & matched thinking on) |
| DeepSeek | `deepseek-flash` (thinking off) | `deepseek-flash` (thinking off & matched thinking on) |
| MiniMax | `minimax-m3.1-flash` + `minimax-m3` (Debate/Arbiter Judge) | `minimax-m3.1-flash` (`minimax-m3` omitted) |
| GLM | `glm-5.3-flashx` | `glm-5.3-flash` |
| MiMo | `mimo-v2.6-flash` | `mimo-v2.6-pro` |

---

## 3. Transition accounting and parametric simulation

Let $p_0$ denote initial accuracy, $\alpha = \mathbb{P}(\text{reject} \mid C)$ the false-rejection rate on correct candidates, $\beta = \mathbb{P}(\text{accept} \mid I)$ the false-acceptance rate on incorrect candidates, $q_{I\to C}$ the repair recovery probability, and $q_{C\to I}$ the probability that repair corrupts a falsely rejected valid answer. One round of review and conditional repair yields

```math
p_1 = p_0(1 - \alpha q_{C\to I}) + (1 - p_0)(1 - \beta) q_{I\to C}, \qquad \Delta p_1 = (1 - p_0)(1 - \beta) q_{I\to C} - p_0 \alpha q_{C\to I}.
```

Iterating $T > 1$ rounds without early stopping converges to $p^{*} = v / (u + v)$ with $u = \alpha q_{C\to I}$ and $v = (1 - \beta) q_{I\to C}$ (with exact 3-state `{C, I_micro, I_subtle}` modeling for tool-augmented verifiers under `early_stop=False`). Stopping upon the first acceptance follows the two-state open recurrence $\mathbf{s}_t = Q^t [p_0,\, 1 - p_0]^\top$ with exact partially-absorbing boundary limits implemented in [`crossverify/markov_theory.py`](crossverify/markov_theory.py).

To check these closed-form recurrences numerically across multiple rounds ($T \in \{1, 2, 3\}$), `scripts/run_benchmark.py` runs a synthetic parametric simulator (`CalibratedReplayBackend`, 180 programmatic tasks × 28 configurations × 100 independent `SeedSequence` seeds). Simulated accuracies agree with the analytical formulas within **0.18 percentage points** in 60,000-trial rollouts and **0.38 percentage points** across the 180-task synthetic grid (`results/crossverify_pareto_benchmark.json`, `v0.3.0`). Note that `CalibratedReplayBackend` models a calibrated confidence estimator with synthetic separation (Cohen's $d \approx 2.0$, AUROC $\approx 0.92$) between correct and incorrect draws (pass `calibrated_confidence=False` for a flat-confidence ablation matching `LiveOpenAIBackend`); these synthetic runs verify the probability algebra and routing mechanics under prescribed transition parameters and do not measure language-model behavior.

Untrusted candidate Python `solve(...)` functions in `code_patch` tasks are strictly AST-validated (banning imports, top-level statements outside `def`, `_`-prefixed attributes/names, and dangerous calls) and executed solely inside timeout-bounded isolated child processes (`crossverify/sandbox.py`, `subprocess.run` with `-I -S` and minimal credential-free environment).

![Analytical phase boundary and multi-round stopping recurrences](assets/verifier_phase_diagram.png)

---

## 4. Reproducibility

```bash
pip install -e ".[dev]"
pytest -q

# Replay the 24-question multi-family & reasoning-control traces offline (add --dry-run to inspect without writing)
python scripts/run_fresh_holdout_multifamily.py --offline

# Replay the 24-question single-model effort control
python scripts/run_fresh_holdout.py
python scripts/run_fresh_holdout.py --high-effort

# Replay the archived 45-task benchmark and parametric simulation, then regenerate all 600-DPI figures
python scripts/run_live_llm_benchmark.py --offline
python scripts/run_benchmark.py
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
