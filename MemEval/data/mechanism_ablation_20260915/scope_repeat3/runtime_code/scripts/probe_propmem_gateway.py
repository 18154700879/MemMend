#!/usr/bin/env python3
"""Probe the gateway roles required by a PropMem profile."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from agents_memory.gateway import (
    chat_completion_kwargs,
    create_openai_client,
    redact_credentials,
    resolve_role_config,
)
from agents_memory.propmem_profiles import PropMemProfile, resolve_propmem_profile


def _role_configs(profile: PropMemProfile, *, include_judge: bool) -> list:
    gateway_url = os.environ.get("GATEWAY_BASE_URL") or os.environ.get(
        "OPENAI_BASE_URL"
    )
    specs = [
        (
            "extraction",
            profile.extraction_model,
            "RETRIEVAL_AGENT_BASE_URL",
            "RETRIEVAL_AGENT_API_KEYS",
            "RETRIEVAL_AGENT_API_KEY",
            gateway_url,
        ),
        (
            "reader",
            profile.reader_model,
            "READER_BASE_URL",
            "READER_API_KEYS",
            "READER_API_KEY",
            gateway_url,
        ),
        (
            "embedding",
            profile.embedding_model,
            "EMBEDDING_BASE_URL",
            "EMBEDDING_API_KEYS",
            "EMBEDDING_API_KEY",
            os.environ.get("LME_EMBEDDING_BASE_URL") or gateway_url,
        ),
    ]
    if include_judge:
        specs.append(
            (
                "evaluator",
                profile.judge_model,
                "EVALUATOR_BASE_URL",
                "EVALUATOR_API_KEYS",
                "EVALUATOR_API_KEY",
                gateway_url,
            )
        )
    return [
        resolve_role_config(
            role,
            model=model,
            base_url_env=base_env,
            keys_env=keys_env,
            single_env=single_env,
            default_base_url=default_url,
        )
        for role, model, base_env, keys_env, single_env, default_url in specs
    ]


def _probe_chat(client, model: str, *, json_mode: bool, temperature) -> None:
    prompt = (
        'Return a JSON object exactly as follows: {"ok": true}.'
        if json_mode
        else "Reply with the single word OK."
    )
    client.chat.completions.create(
        **chat_completion_kwargs(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_output_tokens=64,
            json_mode=json_mode,
            temperature=temperature,
        )
    )


def probe_profile(
    profile: PropMemProfile, *, include_judge: bool = True, reader_only: bool = False
) -> list[dict]:
    """Probe each role in order and return non-secret endpoint metadata."""
    configs = _role_configs(profile, include_judge=include_judge)
    if reader_only:
        configs = [config for config in configs if config.role in ("reader", "evaluator")]
    behavior_by_role = {
        "extraction": profile.extraction,
        "reader": profile.answer,
    }
    results = []
    for config in configs:
        client = create_openai_client(config)
        try:
            if config.role == "embedding":
                response = client.embeddings.create(
                    model=config.model,
                    input=["PropMem gateway availability probe"],
                )
                if not response.data:
                    raise RuntimeError("embedding response contained no vectors")
            else:
                behavior = behavior_by_role.get(config.role)
                _probe_chat(
                    client,
                    config.model,
                    json_mode=behavior.json_mode if behavior else True,
                    temperature=behavior.temperature if behavior else 0.1,
                )
        except Exception as err:
            error = redact_credentials(str(err))
            raise RuntimeError(
                f"Profile {profile.name!r} role {config.role!r} model "
                f"{config.model!r} failed at {config.base_url}: {error}"
            ) from err
        finally:
            client.close()
        results.append(
            {
                "role": config.role,
                "model": config.model,
                "base_url": config.base_url,
                "pool_size": config.pool_size,
                "status": "ok",
            }
        )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=("published", "published_concurrent", "internal_gateway"),
    )
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--reader-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv()
    profile = resolve_propmem_profile(args.profile)
    if profile is None:
        raise ValueError(
            "Set PROPMEM_PROFILE to 'published', 'published_concurrent', "
            "or 'internal_gateway'"
        )
    print(f"Probing PropMem profile: {profile.name}")
    for result in probe_profile(profile, include_judge=not args.skip_judge, reader_only=args.reader_only):
        print(
            f"  {result['role']}: {result['model']} at {result['base_url']} "
            f"({result['pool_size']} credentials) - ok"
        )


if __name__ == "__main__":
    main()
