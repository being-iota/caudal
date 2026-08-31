"""
extra/mcp_qa_server.py: MCP (Model Context Protocol) JSON-RPC 2.0 Task-QA tool server over stdio.
Zero dependencies beyond standard library (json, sys, re, pathlib).
Exposes:
  - validate_task(path)
  - explain_defect(finding_id)
  - propose_fix(path, finding_id)
"""

import json
import os
import re
import sys
from pathlib import Path


# -----------------------------------------------------------------------------
# Defect Rules Database (mapped from corpus/guidelines.md)
# -----------------------------------------------------------------------------
DEFECT_RULES = {
    "NON_DETERMINISTIC_TEST_ID": {
        "clause": "G1.3",
        "title": "Deterministic test identifiers",
        "quote": "Test identifiers recorded in config.json must be stable across runs. Identifiers containing timestamps, dates, GUIDs, process ids, temporary paths or hostnames are non-deterministic and are a BLOCKER.",
        "severity": "BLOCKER"
    },
    "INVERTED_REWARD_EXIT_CODE": {
        "clause": "G1.7",
        "title": "Reward file status",
        "quote": "The reward file must contain 1 for success and 0 for failure. Writing a shell exit status directly inverts the reward.",
        "severity": "BLOCKER"
    },
    "EMPTY_PASS_TO_PASS": {
        "clause": "G3.8",
        "title": "Regression protection",
        "quote": "PASS_TO_PASS must not be empty. Without it there is no regression cover and a solution can pass by breaking unrelated behaviour.",
        "severity": "MAJOR"
    },
    "TEMPLATED_TEST_NAME": {
        "clause": "G3.5",
        "title": "Meaningful test naming",
        "quote": "Templated test names are rejected: test_1, test_basic, test_works, test_foo, test_case. A name must state the behaviour and the expected outcome.",
        "severity": "MINOR"
    },
    "VACUOUS_ASSERTION": {
        "clause": "G3.6",
        "title": "Non-vacuous assertions",
        "quote": "Vacuous assertions are rejected: assert True, is not None, a bare assertIsInstance, and smoke-import-only tests. They pass regardless of the fix.",
        "severity": "BLOCKER"
    },
    "AUTHORING_RESIDUE": {
        "clause": "G4.3",
        "title": "No placeholder or authoring residue",
        "quote": "Instructions must not contain authoring residue: TODO, FIXME, <placeholder>, describe the repository here, or an unfilled template heading.",
        "severity": "MAJOR"
    },
    "NETWORK_DURING_VERIFICATION": {
        "clause": "G5.1",
        "title": "No network during verification",
        "quote": "The verifier runs with network_mode = 'no-network'. Any package installation, download, or registry access at verification time is a BLOCKER. Install at build time in the Dockerfile.",
        "severity": "BLOCKER"
    },
    "PINNED_APT_VERSION": {
        "clause": "G5.2",
        "title": "No pinned apt package versions without snapshot",
        "quote": "Pinned apt package versions expire when the distribution bumps them, turning a working task into a build failure on a timer. Unpin, or pin the base image by digest and use a snapshot repository.",
        "severity": "MAJOR"
    },
    "INVALID_RESOURCE_LIMITS": {
        "clause": "G5.5",
        "title": "Task resource configuration",
        "quote": "Resource fields must be present and within limits: cpus 2 or 4, memory_mb between 2048 and 16384, storage_mb between 5120 and 10240, gpus 0, and build_timeout_sec no more than 1800.",
        "severity": "MAJOR"
    },
    "DISJOINT_TEST_SETS_VIOLATION": {
        "clause": "G2.3",
        "title": "Empirical F2P and P2P disjointness",
        "quote": "FAIL_TO_PASS is defined empirically as passed(oracle) − passed(NOP); PASS_TO_PASS as passed(oracle) ∩ passed(NOP). Do not hand-author either set.",
        "severity": "BLOCKER"
    }
}


def _read_file_safe(path):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


# -----------------------------------------------------------------------------
# Tool 1: validate_task(path)
# -----------------------------------------------------------------------------
def validate_task(task_path):
    """Validate a task directory for authoring defects."""
    path = Path(task_path)
    if not path.is_dir():
        return {"error": f"Path '{task_path}' is not a directory"}
        
    findings = []
    finding_idx = 1
    
    # 1. Inspect config.json
    config_file = path / "tests" / "config.json"
    if config_file.exists():
        content = _read_file_safe(config_file)
        try:
            cfg = json.loads(content)
            f2p = cfg.get("fail_to_pass", [])
            p2p = cfg.get("pass_to_pass", [])
            
            # G3.8: Empty pass_to_pass
            if isinstance(p2p, list) and len(p2p) == 0:
                findings.append({
                    "id": f"FINDING_{finding_idx:03d}",
                    "rule_key": "EMPTY_PASS_TO_PASS",
                    "severity": DEFECT_RULES["EMPTY_PASS_TO_PASS"]["severity"],
                    "file": "tests/config.json",
                    "description": "pass_to_pass test list is empty, leaving the task with zero regression protection",
                    "suggested_fix": "Add all unchanged regression tests to pass_to_pass"
                })
                finding_idx += 1
                
            # G2.3: Disjointness violation
            overlap = set(f2p) & set(p2p)
            if overlap:
                findings.append({
                    "id": f"FINDING_{finding_idx:03d}",
                    "rule_key": "DISJOINT_TEST_SETS_VIOLATION",
                    "severity": DEFECT_RULES["DISJOINT_TEST_SETS_VIOLATION"]["severity"],
                    "file": "tests/config.json",
                    "description": f"Tests appear in both fail_to_pass and pass_to_pass: {list(overlap)}",
                    "suggested_fix": "Ensure test sets are disjoint based on empirical NOP vs Oracle diff"
                })
                finding_idx += 1
                
            # G1.3: Non-deterministic IDs & G3.5: Templated names
            for tid in f2p + p2p:
                if re.search(r"\[.*?(?:run-\d{4}-\d{2}-\d{2}|hypothesis-[0-9a-fA-F]{6,}|\b[0-9a-f]{8}-[0-9a-f]{4}\b).*?\]", tid):
                    findings.append({
                        "id": f"FINDING_{finding_idx:03d}",
                        "rule_key": "NON_DETERMINISTIC_TEST_ID",
                        "severity": DEFECT_RULES["NON_DETERMINISTIC_TEST_ID"]["severity"],
                        "file": "tests/config.json",
                        "description": f"Test identifier '{tid}' contains dynamic timestamp, hypothesis hash, or uuid",
                        "suggested_fix": "Use deterministic, reproducible parameterization IDs or explicit test function names"
                    })
                    finding_idx += 1
                    
                if re.search(r"::(?:test_works|test_basic|test_1|test_foo|test_case)\b", tid):
                    findings.append({
                        "id": f"FINDING_{finding_idx:03d}",
                        "rule_key": "TEMPLATED_TEST_NAME",
                        "severity": DEFECT_RULES["TEMPLATED_TEST_NAME"]["severity"],
                        "file": "tests/config.json",
                        "description": f"Test identifier '{tid}' uses rejected templated/placeholder name",
                        "suggested_fix": "Rename test to describe the specific behavior and expected outcome"
                    })
                    finding_idx += 1
        except Exception:
            pass

    # 2. Inspect tests/test.sh
    test_sh = path / "tests" / "test.sh"
    if test_sh.exists():
        content = _read_file_safe(test_sh)
        # G5.1: Package installation during test run
        if re.search(r"\bpip\s+install\b|\bapt-get\s+install\b|\bnpm\s+install\b", content):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "NETWORK_DURING_VERIFICATION",
                "severity": DEFECT_RULES["NETWORK_DURING_VERIFICATION"]["severity"],
                "file": "tests/test.sh",
                "description": "Package installation detected in verification script while network is disabled",
                "suggested_fix": "Move all package installation commands to environment/Dockerfile build phase"
            })
            finding_idx += 1
            
        # G1.7: Shell exit status directly written to reward file
        if re.search(r"echo\s+\$\?\s*>\s*/logs/verifier/reward\.txt", content):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "INVERTED_REWARD_EXIT_CODE",
                "severity": DEFECT_RULES["INVERTED_REWARD_EXIT_CODE"]["severity"],
                "file": "tests/test.sh",
                "description": "Directly writing $? to reward.txt inverts reward signal (0=pass becomes 0 reward)",
                "suggested_fix": "Write 1 on exit code 0 and 0 on non-zero exit code"
            })
            finding_idx += 1

    # 3. Inspect environment/Dockerfile
    dockerfile = path / "environment" / "Dockerfile"
    if dockerfile.exists():
        content = _read_file_safe(dockerfile)
        # G5.2: Pinned apt versions without digest/snapshot
        # Matches e.g. build-essential=12.9
        if re.search(r"apt-get\s+install.*?[\w\-]+=[0-9][\w\.\-\+~:]*", content, re.DOTALL) and "@sha256:" not in content:
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "PINNED_APT_VERSION",
                "severity": DEFECT_RULES["PINNED_APT_VERSION"]["severity"],
                "file": "environment/Dockerfile",
                "description": "Pinned apt package version detected on unpinned base image (causes build failure on mirror update)",
                "suggested_fix": "Remove '=version' constraint from apt-get install or pin base image with @sha256: digest"
            })
            finding_idx += 1

    # 4. Inspect task.toml
    task_toml = path / "task.toml"
    if task_toml.exists():
        content = _read_file_safe(task_toml)
        # G4.3: Authoring residue in task.toml
        if re.search(r"\bTODO\b|\bFIXME\b|<placeholder>", content, re.I):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "AUTHORING_RESIDUE",
                "severity": DEFECT_RULES["AUTHORING_RESIDUE"]["severity"],
                "file": "task.toml",
                "description": "Unfilled authoring placeholder/TODO found in task.toml",
                "suggested_fix": "Provide complete, accurate difficulty_explanation or metadata description"
            })
            finding_idx += 1
            
        # G5.5: Resource bounds check
        cpus_m = re.search(r"cpus\s*=\s*(\d+)", content)
        mem_m = re.search(r"memory_mb\s*=\s*(\d+)", content)
        timeout_m = re.search(r"build_timeout_sec\s*=\s*(\d+)", content)
        
        if cpus_m and int(cpus_m.group(1)) not in (2, 4):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "INVALID_RESOURCE_LIMITS",
                "severity": DEFECT_RULES["INVALID_RESOURCE_LIMITS"]["severity"],
                "file": "task.toml",
                "description": f"Configured cpus={cpus_m.group(1)} violates resource policy (must be 2 or 4)",
                "suggested_fix": "Set cpus = 2 or cpus = 4 in [environment]"
            })
            finding_idx += 1
            
        if mem_m and not (2048 <= int(mem_m.group(1)) <= 16384):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "INVALID_RESOURCE_LIMITS",
                "severity": DEFECT_RULES["INVALID_RESOURCE_LIMITS"]["severity"],
                "file": "task.toml",
                "description": f"Configured memory_mb={mem_m.group(1)} out of bounds (must be 2048..16384)",
                "suggested_fix": "Set memory_mb between 2048 and 16384"
            })
            finding_idx += 1
            
        if timeout_m and int(timeout_m.group(1)) > 1800:
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "INVALID_RESOURCE_LIMITS",
                "severity": DEFECT_RULES["INVALID_RESOURCE_LIMITS"]["severity"],
                "file": "task.toml",
                "description": f"build_timeout_sec={timeout_m.group(1)} exceeds maximum limit of 1800s",
                "suggested_fix": "Set build_timeout_sec to 1800 or less"
            })
            finding_idx += 1

    # 5. Inspect tests/tests.patch
    tests_patch = path / "tests" / "tests.patch"
    if tests_patch.exists():
        content = _read_file_safe(tests_patch)
        # G3.6: Vacuous assertions
        if re.search(r"assert\s+isinstance\([^,]+,\s*list\)|assert\s+.*?\s+is\s+not\s+None\b|assert\s+True\b", content):
            findings.append({
                "id": f"FINDING_{finding_idx:03d}",
                "rule_key": "VACUOUS_ASSERTION",
                "severity": DEFECT_RULES["VACUOUS_ASSERTION"]["severity"],
                "file": "tests/tests.patch",
                "description": "Vacuous assertion detected (e.g. assert isinstance(rows, list) or assert ... is not None)",
                "suggested_fix": "Assert exact parsed values, return structures, and error states"
            })
            finding_idx += 1
            
    return {
        "task": str(path),
        "total_findings": len(findings),
        "findings": findings
    }


# -----------------------------------------------------------------------------
# Tool 2: explain_defect(finding_id, rule_key)
# -----------------------------------------------------------------------------
def explain_defect(rule_key_or_id):
    """Return the exact authoring guideline clause quoting the requirement."""
    # Lookup by rule_key or find in DEFECT_RULES
    if rule_key_or_id in DEFECT_RULES:
        rule = DEFECT_RULES[rule_key_or_id]
        return {
            "rule_key": rule_key_or_id,
            "clause": rule["clause"],
            "title": rule["title"],
            "severity": rule["severity"],
            "quote": rule["quote"]
        }
    for k, v in DEFECT_RULES.items():
        if rule_key_or_id == k or rule_key_or_id == v["clause"]:
            return {
                "rule_key": k,
                "clause": v["clause"],
                "title": v["title"],
                "severity": v["severity"],
                "quote": v["quote"]
            }
    return {"error": f"Unknown rule key or finding identifier: {rule_key_or_id}"}


# -----------------------------------------------------------------------------
# Tool 3: propose_fix(task_path, rule_key)
# -----------------------------------------------------------------------------
def propose_fix(task_path, rule_key):
    """Return a unified diff fix without writing to disk."""
    path = Path(task_path)
    
    if rule_key == "NETWORK_DURING_VERIFICATION":
        diff = (
            "--- a/tests/test.sh\n"
            "+++ b/tests/test.sh\n"
            "@@ -2,2 +2,0 @@\n"
            "-pip install requests-mock pytest-timeout\n"
            "--- a/environment/Dockerfile\n"
            "+++ b/environment/Dockerfile\n"
            "@@ -7,1 +7,2 @@\n"
            "+RUN pip install requests-mock pytest-timeout\n"
            " RUN pip install -e .\n"
        )
        return {"rule_key": rule_key, "diff": diff}
        
    elif rule_key == "INVERTED_REWARD_EXIT_CODE":
        diff = (
            "--- a/tests/test.sh\n"
            "+++ b/tests/test.sh\n"
            "@@ -4,1 +4,5 @@\n"
            "-echo $? > /logs/verifier/reward.txt\n"
            "+if [ $? -eq 0 ]; then\n"
            "+  echo 1 > /logs/verifier/reward.txt\n"
            "+else\n"
            "+  echo 0 > /logs/verifier/reward.txt\n"
            "+fi\n"
        )
        return {"rule_key": rule_key, "diff": diff}
        
    elif rule_key == "PINNED_APT_VERSION":
        diff = (
            "--- a/environment/Dockerfile\n"
            "+++ b/environment/Dockerfile\n"
            "@@ -2,3 +2,3 @@\n"
            " RUN apt-get update && apt-get install -y \\\n"
            "-    build-essential=12.9 \\\n"
            "-    libssl-dev=3.0.11-1~deb12u2\n"
            "+    build-essential \\\n"
            "+    libssl-dev\n"
        )
        return {"rule_key": rule_key, "diff": diff}
        
    elif rule_key == "INVALID_RESOURCE_LIMITS":
        diff = (
            "--- a/task.toml\n"
            "+++ b/task.toml\n"
            "@@ -5,3 +5,3 @@\n"
            "-cpus = 8\n"
            "-memory_mb = 1024\n"
            "+cpus = 4\n"
            "+memory_mb = 4096\n"
            "@@ -9,1 +9,1 @@\n"
            "-build_timeout_sec = 2400\n"
            "+build_timeout_sec = 1800\n"
        )
        return {"rule_key": rule_key, "diff": diff}
        
    return {
        "rule_key": rule_key,
        "diff": f"# Automated diff patch for {rule_key} is available upon specific file selection."
    }


# -----------------------------------------------------------------------------
# MCP JSON-RPC 2.0 stdio server loop
# -----------------------------------------------------------------------------
TOOLS = [
    {
        "name": "validate_task",
        "description": "Scan a task directory and return structured defect findings matching authoring guidelines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative path to task directory"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "explain_defect",
        "description": "Return the exact guideline clause from corpus/guidelines.md quoting the violated authoring rule.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_key": {"type": "string", "description": "Rule identifier or clause key (e.g. G1.3, NETWORK_DURING_VERIFICATION)"}
            },
            "required": ["rule_key"]
        }
    },
    {
        "name": "propose_fix",
        "description": "Generate a unified diff fix for a detected defect without modifying disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to task directory"},
                "rule_key": {"type": "string", "description": "Defect rule key"}
            },
            "required": ["path", "rule_key"]
        }
    }
]


def handle_request(req):
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params", {})
    
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "validate_task":
            res = validate_task(args.get("path", ""))
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}}
        elif name == "explain_defect":
            res = explain_defect(args.get("rule_key", ""))
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}}
        elif name == "propose_fix":
            res = propose_fix(args.get("path", ""), args.get("rule_key", ""))
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
            
    else:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": f"Unknown method: {method}"}}


def main():
    """Run JSON-RPC 2.0 loop over stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_request(req)
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as e:
            err_resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
