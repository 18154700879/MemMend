"""Resume the existing Web B1 SSE run with four concurrent Reader requests.

Run this file without arguments from the project root. It keeps the original
model, 100k output budget, prompts, validation, and checkpoint identity. A
hash-verified copy of the original launcher also handles an overwritten test.py.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import zlib

ROOT = Path(__file__).resolve().parent
OUTPUT_NAME = (
    "upstream_gateway_web_prefilter_top10_20260901_130444"
    "_review_web_evidence_b1_sse_100k_20260917"
)
CONCURRENCY = 4
METHOD = "saved_web_evidence_review_b1_sse"
FROZEN_LAUNCHER_ZLIB_B64 = (
    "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"
    "twXqvQ=="
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def bootstrap():
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh"))
    if not keys.is_absolute():
        keys = ROOT / keys
    require(keys.is_file(), "Missing keys_pool/set_keys.sh (or KEYS_FILE).")
    command = r'''
set +x
set -euo pipefail
if ! source "$1" >/dev/null 2>&1; then
  set +x
  echo 'ERROR: failed to load Reader credentials' >&2
  exit 1
fi
set +x
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec "$2" "$3" --bootstrapped
'''
    result = subprocess.run(
        ["bash", "-c", command, "web-b1-c4", str(keys),
         sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
    )
    raise SystemExit(result.returncode)


def checked_path(root, name):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts,
            "Invalid frozen method path")
    return root / relative


def original_launcher(root, method_hashes):
    names = [name for name in method_hashes
             if Path(name).parent == Path(".") and name.endswith(".py")]
    require(len(names) == 1, "Cannot identify the original frozen SSE launcher")
    name = names[0]
    path = checked_path(root, name)
    expected = method_hashes[name]
    if path.is_file():
        actual = path.read_bytes()
        if sha256(actual) == expected:
            return name, actual, "original_file"
    frozen = zlib.decompress(base64.b64decode(FROZEN_LAUNCHER_ZLIB_B64))
    # Copy/paste can change newline style or add a BOM. Only an EXACT saved
    # hash match is accepted; the manifest and hashes are never rewritten.
    for newline in (b"\n", b"\r\n"):
        body = frozen.replace(b"\r\n", b"\n").replace(b"\n", newline)
        for candidate in (body, body.rstrip(b"\r\n"), body + newline):
            for prefix in (b"", b"\xef\xbb\xbf"):
                value = prefix + candidate
                if sha256(value) == expected:
                    return name, value, "embedded_copy_verified_against_manifest"
    raise RuntimeError(
        "The saved launcher hash does not match its current file or the bundled original. "
        "No checkpoints were changed. Recover the exact original launcher first."
    )


@contextmanager
def frozen_runner(root, manifest):
    from evaluation import review_web_evidence as web

    identity = manifest["identity"]
    require(identity.get("condition_review_method") == METHOD,
            "This entrypoint only resumes the original Web B1 SSE method")
    hashes = identity["method_sha256"]
    name, code, origin = original_launcher(root, hashes)
    files = {}
    for relative, expected in hashes.items():
        if relative == name:
            continue
        path = checked_path(root, relative)
        require(path.is_file() and sha256(path.read_bytes()) == expected,
                "Frozen method file changed or missing: " + relative)
        files[relative] = path.resolve()
    # Keep every original relative filename and hash without overwriting the
    # user's current test.py. The real review still performs its own full
    # identity check before creating any client or issuing model requests.
    with tempfile.TemporaryDirectory(prefix="web_b1_c4_methods_") as temporary:
        projection = Path(temporary).resolve()
        for relative, path in files.items():
            link = checked_path(projection, relative)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(path)
        launcher = checked_path(projection, name)
        launcher.write_bytes(code)
        module = ModuleType("_frozen_web_b1_sse_c4")
        module.__file__ = str(launcher)
        exec(compile(code, str(launcher), "exec"), module.__dict__)
        settings = identity["settings"]
        require(module.METHOD == METHOD and module.MODEL == settings.get("model")
                and module.MAX_TOKENS == settings.get("max_completion_tokens") == 100000,
                "Saved model or generation settings do not match the frozen launcher")
        old_root = web.REPO_ROOT
        module.CONCURRENCY = CONCURRENCY
        web.REPO_ROOT = projection
        try:
            yield module, {"launcher": name, "launcher_source": origin,
                           "launcher_sha256": hashes[name]}
        finally:
            web.REPO_ROOT = old_root


def resume_review(*, root=None, output_dir=None, source_dir=None):
    from evaluation import review_web_evidence as web

    root = Path(root or ROOT).resolve()
    output = Path(output_dir or root / "runs" / OUTPUT_NAME).resolve()
    manifest_path = output / "answer_review_manifest.json"
    require(manifest_path.is_file(), "Missing original SSE run manifest: " + str(manifest_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = Path(source_dir or manifest["source_run_dir"]).resolve()
    require(source.is_dir(), "Missing saved source run: " + str(source))
    invocation_count = len(manifest.get("invocations", []))
    previous = (manifest.get("invocations") or [{}])[-1].get("runtime_policy", {})
    entrypoint_hash = sha256(Path(__file__).read_bytes())
    with frozen_runner(root, manifest) as (runner, provenance):
        override = {
            "kind": "concurrency_only", "previous_concurrency": previous.get("concurrency"),
            "concurrency": CONCURRENCY, "entrypoint": Path(__file__).name,
            "entrypoint_sha256": entrypoint_hash, **provenance,
            "model_unchanged": True, "max_completion_tokens_unchanged": True,
            "method_files_verified_against_original_manifest": True,
        }
        print(json.dumps({"resume_dir": str(output), "runtime_override": override},
                         ensure_ascii=False, indent=2), flush=True)
        original_write = web.atomic_write_json

        def write_with_runtime_provenance(path, value):
            if (Path(path).resolve() == manifest_path
                    and value.get("fingerprint") == manifest["fingerprint"]
                    and len(value.get("invocations", [])) > invocation_count):
                value["invocations"][-1]["runtime_override"] = dict(override)
            return original_write(path, value)

        web.atomic_write_json = write_with_runtime_provenance
        try:
            return runner.run_review(run_dir=source, output_dir=output)
        finally:
            web.atomic_write_json = original_write


def main():
    if not sys.argv[1:]:
        bootstrap()
    elif sys.argv[1:] == ["--bootstrapped"]:
        resume_review()
    else:
        raise SystemExit("Run this file without arguments.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Run this same concurrency-4 entrypoint again to resume.", file=sys.stderr)
        raise SystemExit(130) from None
