"""
extra/test_mcp_qa.py: Pytest test suite for Task-QA MCP Server detectors.
Includes negative tests verifying clean tasks report zero defects.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from extra.mcp_qa_server import validate_task, explain_defect, propose_fix


def test_clean_cache_eviction_has_zero_findings():
    """G9.1 / Assessment requirement: clean-cache-eviction must yield zero defect findings."""
    res = validate_task("tasks/clean-cache-eviction")
    assert res.get("total_findings") == 0, f"Expected 0 findings on clean task, got: {res.get('findings')}"
    assert len(res.get("findings")) == 0


def test_broken_retry_backoff_detects_all_defects():
    """broken-retry-backoff must detect G1.3 (timestamp), G3.5 (test_works), G3.8 (empty P2P), G5.1 (network in test.sh), G1.7 (exit code in reward.txt), G5.2 (pinned apt)."""
    res = validate_task("tasks/broken-retry-backoff")
    assert res.get("total_findings") > 0
    rule_keys = {f["rule_key"] for f in res.get("findings")}
    
    assert "NON_DETERMINISTIC_TEST_ID" in rule_keys
    assert "TEMPLATED_TEST_NAME" in rule_keys
    assert "EMPTY_PASS_TO_PASS" in rule_keys
    assert "NETWORK_DURING_VERIFICATION" in rule_keys
    assert "INVERTED_REWARD_EXIT_CODE" in rule_keys
    assert "PINNED_APT_VERSION" in rule_keys


def test_broken_csv_parser_detects_all_defects():
    """broken-csv-parser must detect G1.3 (hypothesis hash), G3.5 (test_basic), G2.3 (overlap in f2p & p2p), G5.5 (resource bounds), G3.6 (vacuous assertions)."""
    res = validate_task("tasks/broken-csv-parser")
    assert res.get("total_findings") > 0
    rule_keys = {f["rule_key"] for f in res.get("findings")}
    
    assert "NON_DETERMINISTIC_TEST_ID" in rule_keys
    assert "TEMPLATED_TEST_NAME" in rule_keys
    assert "DISJOINT_TEST_SETS_VIOLATION" in rule_keys
    assert "INVALID_RESOURCE_LIMITS" in rule_keys
    assert "VACUOUS_ASSERTION" in rule_keys


def test_explain_defect_returns_guideline_clause():
    """explain_defect must return exact clause ID and quote from corpus/guidelines.md."""
    res = explain_defect("NETWORK_DURING_VERIFICATION")
    assert res["clause"] == "G5.1"
    assert "no-network" in res["quote"].lower()
    
    res2 = explain_defect("G1.3")
    assert res2["clause"] == "G1.3"
    assert "config.json" in res2["quote"].lower()


def test_propose_fix_returns_valid_unified_diff():
    """propose_fix must return non-empty unified diff without modifying disk."""
    res = propose_fix("tasks/broken-retry-backoff", "NETWORK_DURING_VERIFICATION")
    assert "--- a/tests/test.sh" in res["diff"]
    assert "+++ b/environment/Dockerfile" in res["diff"]
