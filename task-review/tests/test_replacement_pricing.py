"""
task-review/tests/test_replacement_pricing.py: Faithful replacement test suite for Task 3.
One test per requirement in instruction.md, with clear descriptive names and precise assertions.
"""

import pytest
from pricing import apply_discount, UnknownTier


def make_order(amount, qty=1):
    return [{"price": amount, "qty": qty}]


# -----------------------------------------------------------------------------
# Requirement 1: Tier discount (bronze 0%, silver 5%, gold 10%)
# -----------------------------------------------------------------------------
def test_req1_tier_discounts_applied_correctly():
    """Verify tier discounts: bronze gets 0%, silver gets 5%, gold gets 10%."""
    # Bronze: 0% off 100.00 -> 100.00
    assert apply_discount(make_order(100.00), "bronze") == 100.00
    # Silver: 5% off 200.00 -> 190.00
    assert apply_discount(make_order(200.00), "silver") == 190.00
    # Gold: 10% off 200.00 -> 180.00
    assert apply_discount(make_order(200.00), "gold") == 180.00


# -----------------------------------------------------------------------------
# Requirement 2: Bulk discount (> 10,000 gets 2%, exactly 10,000 does not qualify)
# -----------------------------------------------------------------------------
def test_req2_bulk_discount_boundary_more_than_ten_thousand():
    """Verify bulk discount of 2% applies ONLY when post-tier amount is strictly > 10,000."""
    # Exactly 10,000 on bronze: must NOT receive bulk discount -> 10000.00
    assert apply_discount(make_order(10000.00), "bronze") == 10000.00
    # Strictly greater: 10,001 on bronze -> 10001 * 0.98 = 9800.98
    assert apply_discount(make_order(10001.00), "bronze") == 9800.98
    # 20,000 on bronze -> 20000 * 0.98 = 19600.00
    assert apply_discount(make_order(20000.00), "bronze") == 19600.00


# -----------------------------------------------------------------------------
# Requirement 3: Promotional credit & non-negative floor (total >= 0.00)
# -----------------------------------------------------------------------------
def test_req3_promotional_credit_subtraction_and_zero_floor():
    """Verify promotional credit is subtracted after discounts, and total never drops below 0.00."""
    # Credit smaller than total: 100 - 30 = 70.00
    assert apply_discount(make_order(100.00), "bronze", credit=30.00) == 70.00
    # Credit equal to total: 100 - 100 = 0.00
    assert apply_discount(make_order(100.00), "bronze", credit=100.00) == 0.00
    # Credit exceeding total: 100 - 150 = 0.00 (not negative!)
    assert apply_discount(make_order(100.00), "bronze", credit=150.00) == 0.00


# -----------------------------------------------------------------------------
# Requirement 4: Unknown tier raises UnknownTier exception
# -----------------------------------------------------------------------------
def test_req4_unknown_tier_raises_exception():
    """Verify customer_tier that is not bronze/silver/gold raises UnknownTier."""
    with pytest.raises(UnknownTier):
        apply_discount(make_order(100.00), "platinum")
    with pytest.raises(UnknownTier):
        apply_discount(make_order(100.00), "invalid_tier")


# -----------------------------------------------------------------------------
# Requirement 5: Rounding to 2 decimal places with half rounded away from zero
# -----------------------------------------------------------------------------
def test_req5_half_away_from_zero_rounding():
    """Verify rounding to 2 decimal places rounds half away from zero (0.125 -> 0.13)."""
    # 0.125 under standard half-away-from-zero must be 0.13 (Python built-in round gives 0.12)
    assert apply_discount(make_order(0.125), "bronze") == 0.13
    # 0.1255 -> 0.13
    assert apply_discount(make_order(0.1255), "bronze") == 0.13
    # 0.135 -> 0.14
    assert apply_discount(make_order(0.135), "bronze") == 0.14
