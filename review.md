# Task 3: Task Review — `order-pricing-tiered`

## 1. Requirement-to-Test Mapping

We audited all five numbered requirements specified in `instruction.md` against the submitted test suite in `tests/test_pricing.py`.

| Req # | Requirement Summary in `instruction.md` | Test Name(s) in Submitted Suite | Coverage Assessment |
| :--- | :--- | :--- | :--- |
| **1** | **Tier discount:** bronze 0%, silver 5%, gold 10%. | `test_bronze_tier_gets_no_discount`<br>`test_silver_tier_gets_five_percent_off`<br>`test_gold_tier_gets_ten_percent_off` | **Partial/Flawed.** Bronze test passes on unsolved baseline (NOP); silver and gold are covered. |
| **2** | **Bulk discount:** Amount remaining after tier discount **> 10,000** gets 2%. Exactly 10,000 does NOT qualify. | `test_bulk_discount_applies_at_ten_thousand` | **BROKEN (Incorrect Assertion).** Test explicitly asserts discount *at* 10,000, contradicting the spec. |
| **3** | **Promotional credit:** Subtract `credit` after discounts. Returned total must never be below 0.00. | *(None)* | **MISSING.** Zero tests assert credit deduction or the 0.00 floor. |
| **4** | **Unknown tier:** Any invalid `customer_tier` raises `UnknownTier`. | *(None)* | **MISSING.** Zero tests assert exception raising. |
| **5** | **Rounding:** Round to 2 decimal places with halves rounded away from zero (e.g. 0.125 $\to$ 0.13). | `test_total_is_rounded_to_two_places` | **BROKEN (Incorrect Assertion).** Asserts banker's rounding (0.125 $\to$ 0.12), contradicting the spec. |
| **N/A** | *(Unspecified in instructions)* | `test_discount_works` | **VACUOUS / INVALID.** Asserts `is not None` on 50.00 order (violates G3.5 & G3.6). |

---

## 2. Disagreements Between Instruction, Tests, and Reference Solution

| Disagreement Area | What `instruction.md` Specifies | What `after/pricing.py` (Reference) Does | What `tests/test_pricing.py` Checks | Verdict on Which is Wrong |
| :--- | :--- | :--- | :--- | :--- |
| **Bulk Discount Boundary** | Discount applies only if amount is **strictly $> 10,000$**; exactly 10,000 does not qualify. | Uses `if total >= BULK_THRESHOLD:` (applies discount at 10,000). | `assert apply_discount(order(10000.00), "bronze") == 9800.00` | **Both Reference and Test are WRONG.** Both fail to enforce strict inequality. |
| **Credit Non-Negative Floor** | Returned total must **never be below 0.00**, regardless of credit size. | `total = total - credit` without `max(0.0, total)`. Returns negative numbers. | Does not check credit or floor. | **Reference Solution is WRONG.** Fails to floor total at 0.00. |
| **Unknown Tier Validation** | Invalid tier must raise `UnknownTier`. | Properly raises `UnknownTier(customer_tier)`. | Does not check exception raising. | **Test Suite is INCOMPLETE.** Missing coverage for required exception. |
| **Rounding Half-Away-From-Zero** | Halves rounded **away from zero**; $0.125 \to 0.13$. | Uses Python built-in `round(total, 2)` (banker's round-half-to-even: $0.125 \to 0.12$). | `assert apply_discount(order(0.125), "bronze") == 0.12` | **Both Reference and Test are WRONG.** Both implement Banker's rounding instead of half-away-from-zero. |
| **Vacuous Assertion** | Not in instruction. | N/A | `assert apply_discount(...) is not None` | **Test Suite is DEFECTIVE.** Violates G3.5 and G3.6. |

---

## 3. Fail-to-Pass & Pass-to-Pass Audit

### 3.1 Empirical Execution vs `config.json` Claims

We executed `tests/test_pricing.py` in isolated subprocesses against `before/pricing.py` (NOP run) and `after/pricing.py` (Oracle run).

| Test Name | Listed in `config.json` | NOP Run (`before`) | Oracle Run (`after`) | True Transition | Correct Category |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `test_silver_tier_gets_five_percent_off` | `fail_to_pass` | FAILED | PASSED | $0 \to 1$ | `FAIL_TO_PASS` |
| `test_gold_tier_gets_ten_percent_off` | `fail_to_pass` | FAILED | PASSED | $0 \to 1$ | `FAIL_TO_PASS` |
| `test_bulk_discount_applies_at_ten_thousand` | `fail_to_pass` | FAILED | PASSED | $0 \to 1$ | `FAIL_TO_PASS` (Flawed Spec) |
| `test_total_is_rounded_to_two_places` | `fail_to_pass` | **PASSED** | **PASSED** | $1 \to 1$ | **PASS_TO_PASS** (Misclassified) |
| `test_discount_works` | `fail_to_pass` | **PASSED** | **PASSED** | $1 \to 1$ | **PASS_TO_PASS** (Vacuous) |
| `test_bronze_tier_gets_no_discount` | *(Omitted)* | **PASSED** | **PASSED** | $1 \to 1$ | **PASS_TO_PASS** (Omitted) |

### 3.2 Impact on Task Reward and Data Quality
1. **Consequences of False F2P Tests:** `test_total_is_rounded_to_two_places` and `test_discount_works` passed on the untouched repository. Claiming them as `fail_to_pass` inflates the reward score for a model that did nothing, providing false positive gradient signal.
2. **Consequences of Empty `pass_to_pass` ($G3.8$):** Setting `"pass_to_pass": []` strips all regression protection. An agent could completely overwrite `apply_discount` with hardcoded returns for silver and gold while breaking bronze or basic arithmetic, and still achieve a 100% pass score.

---

## 4. Faithful Replacement Test Suite Results

We authored `tests/test_replacement_pricing.py`, implementing one unambiguous test per requirement in `instruction.md`.

```
================================== FAILURES ===================================
FAILED test_req2_bulk_discount_boundary_more_than_ten_thousand
       AssertionError: assert 10001.0 == 9800.98 (bulk applied at 10000)
FAILED test_req3_promotional_credit_subtraction_and_zero_floor
       AssertionError: assert -50.0 == 0.0 (credit > total returned negative)
FAILED test_req5_half_away_from_zero_rounding
       AssertionError: assert 0.12 == 0.13 (banker's rounding used)
========================= 3 failed, 2 passed in 0.04s =========================
```

| Replacement Test | Target Requirement | `before` Run | `after` (Oracle) Run | Status |
| :--- | :--- | :--- | :--- | :--- |
| `test_req1_tier_discounts_applied_correctly` | Req 1: Tier percentages | FAILED | **PASSED** | Valid F2P |
| `test_req2_bulk_discount_boundary_more_than_ten_thousand` | Req 2: Bulk strictly $>10000$ | FAILED | **FAILED** | Reference Bug |
| `test_req3_promotional_credit_subtraction_and_zero_floor` | Req 3: Credit & $\ge 0.00$ floor | FAILED | **FAILED** | Reference Bug |
| `test_req4_unknown_tier_raises_exception` | Req 4: `UnknownTier` error | FAILED | **PASSED** | Valid F2P |
| `test_req5_half_away_from_zero_rounding` | Req 5: Round half-away-from-zero | FAILED | **FAILED** | Reference Bug |

### Shipping Assessment
**This task CANNOT ship in its current state.** The reference solution fails 3 of 5 core requirements under faithful evaluation. A benchmark trained on this data would penalize models that implement correct mathematical rounding and boundary logic.

---

## 5. Review Verdict & Contributor Note

### Verdict: **Fixable (Needs Revision / Resubmission)**
Per Guideline **G8.2**, all defects reside in bundle-editable files (`after/pricing.py`, `tests/test_pricing.py`, `tests/config.json`). Scope must not be reduced.

### Note to Contributor
> "The submitted task contains multiple critical discrepancies between `instruction.md`, `after/pricing.py`, and `tests/config.json`. Specifically:
> 1. In `pricing.py`, bulk discount logic uses `>= 10000` rather than strictly `> 10000`, promotional credit subtraction does not clamp the total at `0.00` (e.g., `max(0.0, total - credit)`), and rounding uses Python's built-in `round()` (banker's round-half-to-even) rather than the required half-away-from-zero (e.g. `Decimal.quantize(ROUND_HALF_UP)`).
> 2. In `tests/test_pricing.py`, `test_bulk_discount_applies_at_ten_thousand` and `test_total_is_rounded_to_two_places` assert incorrect behaviors matching the buggy implementation, while requirements 3 (credit floor) and 4 (`UnknownTier`) have no test coverage.
> 3. In `tests/config.json`, `test_total_is_rounded_to_two_places` and `test_discount_works` pass on the untouched `before` repository and must be moved to `pass_to_pass` alongside `test_bronze_tier_gets_no_discount`.
> 
> Please update the reference implementation and test assertions to strictly conform to all five requirements in `instruction.md` without dropping requirements."
