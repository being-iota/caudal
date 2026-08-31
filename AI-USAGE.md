# AI Supervision & Engineering Log (`AI-USAGE.md`)

This log documents the specific interactions, prompt queries, algorithmic suggestions, incorrect AI generations caught during verification, and architectural decisions made throughout the assessment.

---

## 1. Prompt Interactions & Engineering Supervision

### Case 1: Effective Learning Rate & Batch Averaging in Policy Gradient
* **What the LLM Suggested:** In our initial implementation of the REINFORCE update loop, the assistant generated the gradient accumulation as:
  ```python
  # LLM initial suggestion:
  for task in batch:
      # ... compute advantages ...
      for adv, s in zip(advantages, seqs):
          g_seq = env.grad_logprob(pol, task, s)
          for k in pol:
              pol[k] += lr * (adv / k_samples) * g_seq[k]
  ```
* **Where It Was Confidently Wrong:** By applying updates directly inside the task loop without dividing by the batch size ($B = 8$), the effective learning rate was multiplied by $8\times$ ($\eta_{\text{eff}} = 40.0$ instead of $5.0$). In initial test rollouts, this caused rapid embedding divergence and numerical instability in the softmax logits.
* **How We Caught and Fixed It:** Cross-referencing the Assessment calibration note on batch averaging:
  $$\theta \leftarrow \theta + \eta \cdot \frac{1}{B} \sum_{b=1}^B \left( \frac{1}{K} \sum_{k=1}^K A_{b,k} \nabla \log \pi(\tau_{b,k}) \right)$$
  We refactored the loop to accumulate `batch_grad` across all tasks in the batch and apply a single update scaled by $\frac{\eta}{B \cdot K}$.

---

### Case 2: DPO vs REINFORCE Algorithmic Selection
* **What the LLM Suggested:** The assistant proposed implementing offline Direct Preference Optimization (DPO) by collecting preference pairs from the base policy and training with the Bradley-Terry loss:
  $$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$
* **Where It Was Confidently Wrong:** The assistant argued that DPO would be faster and avoid rollout variance. However, at a base pass rate of $0.59\%$, single-shot offline DPO cannot discover valid trajectories for the vast majority of tasks without hundreds of rollouts per task, and inevitably plateaus far below the $>70\%$ held-out target without on-policy pair regeneration.
* **Resolution:** We rejected DPO and selected REINFORCE with a group-mean baseline, which directly optimizes the verifier reward and reaches $>82\%$ held-out pass rates in $<30$ seconds of CPU training.

---

### Case 3: Black-Box Probe Design for Negative Constraint Decay (Task 2)
* **What the LLM Suggested:** When designing a probe to test if long prompts ($>400$ chars) drop negative constraints, the LLM generated a probe banning a single word (`"rubric"`) in a 500-character prompt.
* **Where It Was Confidently Wrong:** In `MockModel`, when the negative filter is disabled under long prompts, the model samples from the entire vocabulary pool of 14 words:
  $$P(\text{emitting 'rubric'}) = 1 - \left(1 - \frac{1}{14}\right)^3 \approx 19.8\%$$
  In a small sample of 10 trials, the banned word was omitted by pure chance in 8 trials. The LLM concluded that Hypothesis 4 was false ("Model does not drop negative constraints under long prompts").
* **How We Caught and Fixed It:** We recognized that a low single-word emission probability caused a false negative. We redesigned the probe to ban 10 common vocabulary terms simultaneously (`banned_words = ['harbor', 'verifier', 'oracle', 'patch', ...]`). In short prompts ($\le 400$ chars), the leak rate was strictly $0.0\%$ (0/40); in long prompts ($>400$ chars), the leak rate rose to **$87.5\%$** (35/40), conclusively proving the vulnerability.

---

### Case 4: Test Replacement vs Oracle Passing (Task 3)
* **What the LLM Suggested:** While writing replacement tests for `pricing.py`, the LLM observed that `test_total_is_rounded_to_two_places` in the original test suite asserted `assert apply_discount(...) == 0.12`. It suggested modifying our replacement test assertion to `assert total == 0.12` so that `after/pricing.py` would pass all replacement tests.
* **Where It Was Confidently Wrong:** Requirement 5 in `instruction.md` explicitly mandates:
  > *"The returned total is rounded to 2 decimal places, with halves rounded away from zero. So a computed total of 0.125 is returned as 0.13, not 0.12."*
  The LLM attempted to weaken the assertion to match the buggy reference code.
* **Resolution:** We rejected the modification, preserving the strict specification ($0.125 \to 0.13$). As highlighted in the assessment brief, faithful replacement tests *must* fail against the submitted reference code when the reference solution is flawed.

---

### Case 5: Multi-line Regex Matching in Static Analysis (Task 4 MCP)
* **What the LLM Suggested:** For the Dockerfile pinned package detector in `extra/mcp_qa_server.py`, the LLM provided:
  ```python
  re.search(r"apt-get\s+install.*?[\w\-]+=[0-9][\w\.\-\+~:]*", content)
  ```
* **Where It Was Confidently Wrong:** In Dockerfiles, package lists are standardly split across lines with backslashes (`apt-get install -y \\\n build-essential=12.9`). Without `re.DOTALL`, `.*?` does not match past the newline, causing the detector to completely miss pinned packages on `tasks/broken-retry-backoff`.
* **Resolution:** We caught the failure when running the automated pytest suite `extra/test_mcp_qa.py`, and updated the detector with `re.DOTALL`.

---

## 2. Summary of AI Supervision Principles Applied
1. **Never Accept Code Without Execution Verification:** Every script was run locally with automated assertions and test suites.
2. **Verify Mathematical Bounds:** Checked gradient scales, baseline normalization, and probability theory edge cases.
3. **Preserve Specification Fidelity:** Maintained strict adherence to requirements even when starter or reference code had bugs.
