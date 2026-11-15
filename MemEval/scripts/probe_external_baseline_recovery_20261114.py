#!/usr/bin/env python3
"""One cached 16-input embedding health check using the campaign's RPM gate."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evimem_gateway_runtime import bootstrap
from agents_memory.external_baseline_transport import SharedGateway, _GlobalPacer
from run_external_baselines_20261114 import DEFAULT_RUN, load_protocol, sealed_write


def main():
    os.environ["OPENAI_TIMEOUT_SECONDS"] = "90"
    bootstrap()
    protocol = load_protocol(DEFAULT_RUN)
    directory = DEFAULT_RUN / "runtime_diagnostics/network_recovery_20261114/probe"
    gateway = SharedGateway(directory, protocol["transport"])
    gateway.pacer = _GlobalPacer(DEFAULT_RUN / "transport")
    receipt = {"started_at": datetime.now(timezone.utc).isoformat(),
               "kind": "embedding", "batch_size": 16,
               "model": "text-embedding-3-small", "dimension": 1536,
               "shared_campaign_rpm": 100, "http_timeout_seconds": 90}
    try:
        result = gateway.scoped("diagnostic", "network-recovery").embed(
            [f"Network recovery check for memory embedding number {i}." for i in range(16)],
            stage="network_recovery/embedding", request_id="network_recovery_20261114/batch16")
        assert len(result) == 16 and all(len(row) == 1536 for row in result)
        receipt.update(status="complete", vectors=len(result))
    except Exception as error:
        receipt.update(status="error", error_type=type(error).__name__,
                       status_code=getattr(error, "status_code", None))
    receipt["completed_at"] = datetime.now(timezone.utc).isoformat()
    sealed_write(directory / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    return int(receipt["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
