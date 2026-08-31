"""
extra/mcp_client_demo.py: MCP Client demonstration executing JSON-RPC 2.0 requests over stdio.
Generates full transcript showing tools/list and tools/call on tasks/ fixtures.
"""

import json
import os
import subprocess
import sys


def run_mcp_session():
    os.makedirs("results", exist_ok=True)
    server_path = os.path.abspath("extra/mcp_qa_server.py")
    
    proc = subprocess.Popen(
        [sys.executable, server_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )
    
    transcript = []
    
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "validate_task",
                "arguments": {"path": "tasks/clean-cache-eviction"}
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "validate_task",
                "arguments": {"path": "tasks/broken-retry-backoff"}
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "explain_defect",
                "arguments": {"rule_key": "NETWORK_DURING_VERIFICATION"}
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "propose_fix",
                "arguments": {
                    "path": "tasks/broken-retry-backoff",
                    "rule_key": "NETWORK_DURING_VERIFICATION"
                }
            }
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "validate_task",
                "arguments": {"path": "tasks/broken-csv-parser"}
            }
        }
    ]
    
    for req in requests:
        req_line = json.dumps(req)
        proc.stdin.write(req_line + "\n")
        proc.stdin.flush()
        
        resp_line = proc.stdout.readline()
        resp = json.loads(resp_line)
        
        transcript.append({
            "request": req,
            "response": resp
        })
        
    proc.terminate()
    
    with open("results/mcp_transcript.json", "w") as f:
        json.dump(transcript, f, indent=2)
        
    print("Successfully ran MCP client session with 6 requests. Transcript saved to results/mcp_transcript.json")


if __name__ == "__main__":
    main = run_mcp_session
    main()
