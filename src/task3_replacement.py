"""
src/task3_replacement.py: Review & validation script for Task 3.
Runs original and replacement test suites in isolated subprocesses against
before/pricing.py and after/pricing.py.
"""

import json
import os
import subprocess
import sys


def run_pytest_isolated(target_dir, test_file):
    """Run pytest in an isolated subprocess with PYTHONPATH pointed to target_dir."""
    abs_target = os.path.abspath(target_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = abs_target + os.pathsep + env.get("PYTHONPATH", "")
    
    cmd = [
        sys.executable,
        "-m", "pytest",
        test_file,
        "-v",
        "--tb=short"
    ]
    
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    
    passed = []
    failed = []
    
    for line in proc.stdout.splitlines():
        if " PASSED" in line:
            test_id = line.split()[0].replace("\\", "/")
            passed.append(test_id)
        elif " FAILED" in line:
            test_id = line.split()[0].replace("\\", "/")
            failed.append(test_id)
            
    return {
        "exit_code": proc.returncode,
        "passed": sorted(passed),
        "failed": sorted(failed),
        "stdout": proc.stdout
    }


def main():
    os.makedirs("results/task3", exist_ok=True)
    print("=" * 60)
    print("Task 3: Original Test Suite Execution (Isolated Subprocesses)")
    print("=" * 60)
    
    orig_test_path = "task-review/tests/test_pricing.py"
    orig_before = run_pytest_isolated("task-review/before", orig_test_path)
    orig_after = run_pytest_isolated("task-review/after", orig_test_path)
    
    print("\n[Original Tests on BEFORE (NOP run)]:")
    print("  Exit Code:", orig_before["exit_code"])
    print("  Passed:", orig_before["passed"])
    print("  Failed:", orig_before["failed"])
    
    print("\n[Original Tests on AFTER (Oracle run)]:")
    print("  Exit Code:", orig_after["exit_code"])
    print("  Passed:", orig_after["passed"])
    print("  Failed:", orig_after["failed"])
    
    orig_f2p = sorted(list(set(orig_after["passed"]) - set(orig_before["passed"])))
    orig_p2p = sorted(list(set(orig_after["passed"]) & set(orig_before["passed"])))
    
    print("\nEmpirical F2P (Passed in Oracle - Passed in NOP):", orig_f2p)
    print("Empirical P2P (Passed in Oracle & Passed in NOP):", orig_p2p)
    
    print("\n" + "=" * 60)
    print("Task 3: Faithful Replacement Test Suite Execution")
    print("=" * 60)
    
    repl_test_path = "task-review/tests/test_replacement_pricing.py"
    repl_before = run_pytest_isolated("task-review/before", repl_test_path)
    repl_after = run_pytest_isolated("task-review/after", repl_test_path)
    
    print("\n[Replacement Tests on BEFORE (NOP run)]:")
    print("  Exit Code:", repl_before["exit_code"])
    print("  Passed:", repl_before["passed"])
    print("  Failed:", repl_before["failed"])
    
    print("\n[Replacement Tests on AFTER (Oracle run)]:")
    print("  Exit Code:", repl_after["exit_code"])
    print("  Passed:", repl_after["passed"])
    print("  Failed:", repl_after["failed"])
    
    repl_f2p = sorted(list(set(repl_after["passed"]) - set(repl_before["passed"])))
    repl_p2p = sorted(list(set(repl_after["passed"]) & set(repl_before["passed"])))
    
    print("\nReplacement Suite F2P:", repl_f2p)
    print("Replacement Suite P2P:", repl_p2p)
    
    results = {
        "original_suite": {
            "before": {
                "exit_code": orig_before["exit_code"],
                "passed": orig_before["passed"],
                "failed": orig_before["failed"]
            },
            "after": {
                "exit_code": orig_after["exit_code"],
                "passed": orig_after["passed"],
                "failed": orig_after["failed"]
            },
            "empirical_f2p": orig_f2p,
            "empirical_p2p": orig_p2p,
            "config_f2p": [
                "tests/test_pricing.py::test_silver_tier_gets_five_percent_off",
                "tests/test_pricing.py::test_gold_tier_gets_ten_percent_off",
                "tests/test_pricing.py::test_bulk_discount_applies_at_ten_thousand",
                "tests/test_pricing.py::test_total_is_rounded_to_two_places",
                "tests/test_pricing.py::test_discount_works"
            ],
            "config_p2p": []
        },
        "replacement_suite": {
            "before": {
                "exit_code": repl_before["exit_code"],
                "passed": repl_before["passed"],
                "failed": repl_before["failed"]
            },
            "after": {
                "exit_code": repl_after["exit_code"],
                "passed": repl_after["passed"],
                "failed": repl_after["failed"]
            },
            "f2p": repl_f2p,
            "p2p": repl_p2p
        }
    }
    
    with open("results/task3/task3_test_runs.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved test run results to results/task3/task3_test_runs.json")


if __name__ == "__main__":
    main()
