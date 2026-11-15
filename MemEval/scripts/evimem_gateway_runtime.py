#!/usr/bin/env python3
"""Load the existing authorized gateway credential privately, then probe or run.

The bootstrap output and credential values never enter command lines or logs.
This wrapper is operational only; experiment identities belong to the runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
KEYS_FILE = Path("/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh")
APPID = "2037136333164175449"


def bootstrap():
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set +x; source "$1" >/dev/null 2>&1 || exit 9; env -0',
            "load-evimem-credentials",
            str(KEYS_FILE),
        ],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError("Credential bootstrap failed; private output suppressed")
    env = dict(item.decode().split("=", 1) for item in result.stdout.split(b"\0") if b"=" in item)
    keys = [
        k.strip() for k in env.get("OPENAI_API_KEYS", "").replace("\n", ",").split(",") if k.strip()
    ]
    if not keys:
        keys = [env.get("OPENAI_API_KEY", "")]
    selected = [k for k in keys if APPID in k]
    if len(selected) != 1 or selected[0] != keys[0]:
        raise RuntimeError("Authorized app must match exactly the first stored credential")
    base_url = env.get("OPENAI_BASE_URL", "https://aigc.sankuai.com/v1/openai/native")
    for role in ("READER", "EVALUATOR"):
        os.environ[f"{role}_API_KEYS"] = os.environ[f"{role}_API_KEY"] = selected[0]
        os.environ[f"{role}_BASE_URL"] = base_url
    return {
        "authorized_appid": APPID,
        "credential_sha256": hashlib.sha256(selected[0].encode()).hexdigest(),
        "base_url": base_url,
    }


def probe_one(role, model, effort, cap, payload_chars=0):
    from agents_memory.evimem_validation_transport import make_client

    started = time.monotonic()
    record = {
        "role": role,
        "requested_model": model,
        "reasoning_effort": effort,
        "max_completion_tokens": cap,
        "diagnostic_padding_chars": payload_chars,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        client = make_client(role, model, requests_per_minute=30)
        response = client.chat.completions.create(
            model=model,
            reasoning_effort=effort,
            max_completion_tokens=cap,
            messages=[
                {"role": "user", "content": (
                    'Return exactly this JSON object: {"ready": true}'
                    + ("\nIgnore this diagnostic padding:\n" + "x" * payload_chars
                       if payload_chars else "")
                )}
            ],
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        record.update(
            status="complete",
            response_model=response.model,
            finish_reason=choice.finish_reason,
            content=choice.message.content,
            usage=response.usage.model_dump() if response.usage else None,
        )
    except Exception as exc:
        record.update(status="error", error_type=type(exc).__name__)
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            record["status_code"] = code
        # Structural errors only: exception text can contain headers or tokens.
        cause = exc.__cause__
        if cause is not None:
            record["cause_type"] = type(cause).__name__
        chain, visited = [], set()
        while cause is not None and id(cause) not in visited:
            visited.add(id(cause))
            item = {"type": type(cause).__name__}
            errno = getattr(cause, "errno", None)
            if isinstance(errno, int):
                item["errno"] = errno
            # Only fixed diagnostic labels leave this process, never raw errors.
            message = str(cause).lower()
            signals = {
                "permission_denied": ("operation not permitted", "permission denied"),
                "dns_resolution": (
                    "name or service not known", "nodename nor servname", "name resolution"
                ),
                "connection_reset": ("connection reset", "broken pipe"),
                "tls_verification": ("certificate verify failed", "certificate_verify_failed"),
                "timeout": ("timed out", "timeout"),
                "server_disconnect": ("server disconnected", "peer closed"),
                "connection_refused": ("connection refused",),
            }
            item["signals"] = [name for name, patterns in signals.items()
                               if any(pattern in message for pattern in patterns)]
            chain.append(item)
            cause = cause.__cause__ or cause.__context__
        record["cause_chain"] = chain
    record["elapsed_seconds"] = time.monotonic() - started
    return record


def run_blind(arguments):
    """Dispatch the frozen blind audit; only judging needs gateway credentials."""
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    if not arguments or arguments[0] not in {"prepare", "attach", "judge", "summarize"}:
        print(json.dumps({"status": "error", "error_type": "InvalidBlindCommand"}), file=sys.stderr)
        return 2
    try:
        if arguments[0] == "judge":
            bootstrap()
        from audit_evimem_edit_blind import main as audit_main

        return audit_main(arguments)
    except Exception as exc:
        # Avoid printing exception text: gateway failures may include private headers.
        print(
            json.dumps({"status": "error", "error_type": type(exc).__name__}),
            file=sys.stderr,
        )
        return 1


def run_operational(command, arguments):
    """Dispatch narrow operations before any gateway credential bootstrap."""
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    allowed = {
        "schema-recover": {"inspect", "recover"},
        "blind-schema-recover": {"inspect", "recover"},
        "blind-v2-schema-recover": {"inspect", "recover"},
        "blind-v2": {"attach", "smoke", "judge", "summarize"},
        "set-workers": {"inspect", "apply"},
        "trajectory-transfer": {"prepare", "run", "export", "status"},
        "trajectory-score": {"prepare", "run", "export", "status"},
        "trajectory-canonical": {"prepare", "run", "export", "analyze", "status"},
    }
    if command not in allowed or not arguments or arguments[0] not in allowed[command]:
        print(
            json.dumps({"status": "error", "error_type": "InvalidOperationalCommand"}),
            file=sys.stderr,
        )
        return 2
    try:
        if command == "schema-recover":
            # The recovery tool owns bootstrap, only after both exclusive locks.
            from recover_evimem_reader_schema import main as operation_main
        elif command == "blind-schema-recover":
            # Preserve lock-before-bootstrap in the bounded blind recovery helper.
            from recover_evimem_blind_schema import main as operation_main
        elif command == "blind-v2-schema-recover":
            from recover_evimem_blind_v2_schema import main as operation_main
        elif command == "blind-v2":
            # V2 owns bootstrap after its preflight and exclusive output lock.
            from audit_evimem_edit_blind_v2 import main as operation_main
        elif command == "trajectory-transfer":
            from run_evimem_trajectory_transfer import main as operation_main
        elif command == "trajectory-score":
            from score_evimem_trajectory_transfer import main as operation_main
        elif command == "trajectory-canonical":
            from canonicalize_evimem_trajectory_scores import main as operation_main
        else:
            from set_evimem_workers import main as operation_main

        return operation_main(arguments)
    except Exception as exc:
        print(
            json.dumps({"status": "error", "error_type": type(exc).__name__}),
            file=sys.stderr,
        )
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--payload-chars", type=int, default=0)
    execute = sub.add_parser("exec")
    execute.add_argument("arguments", nargs=argparse.REMAINDER)
    campaign = sub.add_parser("campaign")
    campaign.add_argument("arguments", nargs=argparse.REMAINDER)
    mechanism = sub.add_parser("mechanism")
    mechanism.add_argument("arguments", nargs=argparse.REMAINDER)
    joint = sub.add_parser("joint")
    joint.add_argument("arguments", nargs=argparse.REMAINDER)
    selected = sub.add_parser("selected")
    selected.add_argument("arguments", nargs=argparse.REMAINDER)
    blind = sub.add_parser("blind")
    blind.add_argument("arguments", nargs=argparse.REMAINDER)
    schema_recover = sub.add_parser("schema-recover")
    schema_recover.add_argument("arguments", nargs=argparse.REMAINDER)
    blind_schema_recover = sub.add_parser("blind-schema-recover")
    blind_schema_recover.add_argument("arguments", nargs=argparse.REMAINDER)
    blind_v2_schema_recover = sub.add_parser("blind-v2-schema-recover")
    blind_v2_schema_recover.add_argument("arguments", nargs=argparse.REMAINDER)
    blind_v2 = sub.add_parser("blind-v2")
    blind_v2.add_argument("arguments", nargs=argparse.REMAINDER)
    set_workers = sub.add_parser("set-workers")
    set_workers.add_argument("arguments", nargs=argparse.REMAINDER)
    for name in ("trajectory-transfer", "trajectory-score", "trajectory-canonical"):
        operation = sub.add_parser(name)
        operation.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "blind":
        return run_blind(args.arguments)
    if args.command in {
        "schema-recover", "blind-schema-recover", "blind-v2-schema-recover", "blind-v2",
        "set-workers",
        "trajectory-transfer", "trajectory-score", "trajectory-canonical",
    }:
        return run_operational(args.command, args.arguments)
    metadata = bootstrap()
    if args.command == "probe":
        if not 0 <= args.payload_chars <= 200000:
            raise ValueError("Diagnostic padding must be between 0 and 200000 characters")
        os.environ["OPENAI_TIMEOUT_SECONDS"] = "90"
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(probe_one, "reader", "gpt-5.6-sol", "low", 16384, args.payload_chars),
                pool.submit(probe_one, "evaluator", "gpt-5.2", "none", 512, args.payload_chars),
            ]
            records = [future.result() for future in futures]
        output = {"gateway": metadata, "probes": records}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(output, indent=2), flush=True)
        return 0 if all(r["status"] == "complete" for r in records) else 1
    arguments = args.arguments
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    if args.command == "campaign":
        from evimem_validation_campaign import main as campaign_main

        return campaign_main(arguments)
    if args.command == "mechanism":
        from run_evimem_mechanisms import main as mechanism_main

        return mechanism_main(arguments)
    if args.command == "joint":
        from run_evimem_joint import main as joint_main

        return joint_main(arguments)
    if args.command == "selected":
        from evimem_selected_campaign import main as selected_main

        return selected_main(arguments)
    from run_evimem_validation import main as runner_main

    sys.argv = [str(ROOT / "scripts/run_evimem_validation.py"), *arguments]
    runner_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
