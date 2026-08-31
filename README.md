# Caudal AI Labs — Research Internship Assessment (Part 3: Build)

A reproducible, CPU-only research implementation covering post-training in simulation, empirical black-box model weakness probing, and adversarial task review, along with an MCP Task-QA server and guideline retrieval evaluation.

Runs offline with zero external API calls, zero GPU dependencies, and fixed seeds.

---

## Results Summary

- **Task 1 (Post-Training in Simulation):**
  - Untrained baseline: **0.59%** (train), **0.62%** (held-out).
  - REINFORCE + group-mean baseline (5 seeds): **85.36% ± 3.03%** train, **82.05% ± 5.56%** held-out ($>70\%$ target cleared across all seeds), with policy drift $\bar{D}_{KL} = 9.25 \pm 0.18\text{ nats}$.
  - Reward Hacking: Flawed reward climbed to **97.12%** while the honest verifier remained at **14.00%**. Restoring strict multi-constraint verification resolved the divergence ($\text{KL} = 9.25 > 0$, no policy collapse).
  - Failure Analysis: Standard deep learning rate ($\eta = 0.01$) flatlined at **1.00%** held-out pass rate due to unnormalized linear embedding parameter scales.
- **Task 2 (Model Weakness Memo):**
  - 6 statistically validated failure modes using $N=40$ matched probe/control pairs (two-sided exact McNemar $p < 10^{-10}$, Fisher $p < 10^{-16}$): Lost-in-the-Middle recall, 7-item list truncation, constraint capacity dropoff beyond 3 rules, negative constraint deactivation under long prompts ($>400$ chars), JSON schema degradation under numerical load, and sycophantic reversal under mild pushback.
  - 1 tested and disproved hypothesis: Case-sensitivity in fact query keys ($0/40$ failures on uppercase queries).
  - 4,000-unit data acquisition and verification specification to remediate sycophancy.
- **Task 3 (Reviewing a Submitted Task):**
  - Audited `order-pricing-tiered`: identified specification-implementation divergence on bulk discount boundary ($>10000$ vs $\ge 10000$), missing non-negative promotional credit floor, untested `UnknownTier`, and banker's rounding vs half-away-from-zero ($0.125 \to 0.12$ vs $0.13$).
  - Authored a faithful replacement test suite that fails 3 of 5 tests against `after/pricing.py`. Verdict: Fixable (Needs Revision).
- **Extra Tasks (Option A & Option B):**
  - Option A: MCP JSON-RPC 2.0 Task-QA tool server over stdio (`validate_task`, `explain_defect`, `propose_fix`), verified with negative tests on clean tasks (5/5 tests passing).
  - Option B: BM25 vs TF-IDF benchmark on 28 reviewer complaints against `corpus/guidelines.md` (BM25: **71.4% Recall@1**, **82.1% Recall@3**, **0.772 MRR**).

---

## Quickstart & Reproducibility

### Setup
```bash
pip install -r requirements.txt
```

### Run Experiments
```bash
# Task 1: Policy gradient post-training & reward hacking
python src/task1_train.py

# Task 2: Empirical black-box probing harness
python src/task2_probes.py

# Task 3: Isolated test review on before/after implementations
python src/task3_replacement.py

# Run all test suites (including MCP QA detector negative tests)
pytest

# Extra: Guideline retrieval benchmark
python extra/retrieval_bench.py
```

---

## Repository Structure

```
caudal/
├── README.md                 # Project documentation & reproduction guide
├── AI-USAGE.md               # Engineering log of AI supervision & caught failure modes
├── task1-report.md           # Task 1 writeup (curves, reward hacking, collapse check, failure run)
├── memo.md                   # Task 2 weakness memo (empirical claims, control pairs, data buy plan)
├── review.md                 # Task 3 review (requirement mapping, F2P/P2P audit, replacement tests)
├── requirements.txt          # Minimal dependencies (numpy, pytest, matplotlib)
├── pytest.ini                # Pytest discovery configuration
│
├── toy_env.py                # Constrained token generation environment
├── mock_model.py             # Frontier model stand-in
│
├── src/                      # Source implementations
│   ├── task1_train.py        # REINFORCE training, multi-seed evaluation, reward hacking
│   ├── task2_probes.py       # Empirical probing harness with exact McNemar/Fisher statistics
│   └── task3_replacement.py  # Isolated subprocess test runner for Task 3
│
├── task-review/              # Task 3 fixture bundle
│   ├── instruction.md        # 5 pricing requirements
│   ├── before/pricing.py     # Unsolved baseline
│   ├── after/pricing.py      # Reference solution
│   └── tests/
│       ├── config.json       # F2P / P2P configuration
│       ├── test_pricing.py   # Submitted test suite
│       └── test_replacement_pricing.py # Faithful replacement test suite
│
├── results/                  # Experimental evidence & generated metrics
│   ├── task1/
│   │   ├── task1_learning_curves.png  # Multi-seed training curves & KL divergence
│   │   ├── task1_metrics.json         # Raw metrics across all 5 seeds
│   │   └── task1_reward_hacking.png   # Flawed metric vs honest verifier divergence
│   ├── task2/
│   │   └── probe_results.json         # Empirical probe/control statistics & exact p-values
│   ├── task3/
│   │   └── task3_test_runs.json       # Subprocess test outputs on before/after
│   └── mcp_transcript.json            # Option A JSON-RPC 2.0 stdio transcript
│
├── tasks/                    # Harbor layout fixtures (clean & broken tasks)
├── corpus/                   # Guideline rules excerpt (corpus/guidelines.md)
│
└── extra/                    # Optional Task Implementations
    ├── mcp_qa_server.py      # Model Context Protocol JSON-RPC 2.0 stdio server
    ├── test_mcp_qa.py        # Detector test suite with clean task negative tests
    ├── mcp_client_demo.py    # Client demonstration transcript generator
    ├── eval_queries.json     # 28 reviewer evaluation queries
    └── retrieval_bench.py    # Guideline retrieval benchmark (BM25 vs TF-IDF)
```

---

## Detailed Notes & Limitations

### Why Static Analysis Cannot Replace Runtime Verification
Static screening tools (like the MCP server in `extra/mcp_qa_server.py`) catch syntactic errors, pinned dependencies, malformed configs, and vacuous assertions. However, they fundamentally cannot detect:
1. **Semantic Drift:** A static analyzer cannot verify whether `total >= 10000` satisfies `"more than 10,000"`, or whether `round(0.125, 2)` complies with `"round half away from zero"`.
2. **Dynamic Non-Determinism:** Flaky tests, wall-clock timing assertions, and unseeded randomness only manifest during runtime execution.
3. **Distributional Generalization:** Static checks cannot evaluate whether a policy has learned the general constraint structure or merely memorized training fixtures.

### Future Improvements
1. **Task 1:** Integrate Generalized Advantage Estimation (GAE) and clipped surrogate objectives (PPO) with dynamic KL penalty scheduling.
2. **Task 2:** Broaden probing to multi-turn adversarial injection and temperature sensitivity sweeps ($T \in [0.1, 1.0]$).
3. **Task 3 & Extra:** Extend the MCP server with AST-level semantic diff checkers to automatically compare natural language specification clauses against test assertion boundaries.
