"""PropMem: proposition-based entity-centric retrieval."""

import os

from agents_memory.gateway import create_openai_client, resolve_role_config
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_profiles import (
    resolve_propmem_profile,
    validate_profile_model_environment,
)
from agents_memory.propmem_retrieval import (
    PropMemRetrievalConfig,
    resolve_propmem_retrieval,
)
from agents_memory.systems._helpers import _qa_results

SYSTEM_INFO = {
    "architecture": "proposition-based entity-centric retrieval",
    "infrastructure": "vector store + BM25",
}


def _role_model(env_name: str, fallback: str) -> str:
    return os.environ.get(env_name, fallback)


def run(
    conv: dict,
    llm_model: str,
    run_judge: bool,
    category_names: dict | None = None,
    judge_fn: str | None = None,
    on_result=None,
    retrieval_config: PropMemRetrievalConfig | None = None,
) -> list[dict]:
    profile = resolve_propmem_profile()
    retrieval_config = retrieval_config or resolve_propmem_retrieval()
    if profile is not None:
        validate_profile_model_environment(profile)
    if profile is None:
        try:
            reader_concurrency = int(os.environ.get("READER_CONCURRENCY", "10"))
        except ValueError as err:
            raise ValueError("READER_CONCURRENCY must be an integer") from err
        if reader_concurrency < 1:
            raise ValueError("READER_CONCURRENCY must be positive")
        judge_concurrency = 1
        extraction_model = _role_model("RETRIEVAL_AGENT_MODEL", llm_model)
        reader_model = _role_model("READER_MODEL", extraction_model)
        embedding_model = os.environ.get(
            "EMBEDDING_MODEL",
            os.environ.get("LME_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    else:
        reader_concurrency = profile.answer_concurrency
        judge_concurrency = profile.judge_concurrency
        extraction_model = profile.extraction_model
        reader_model = profile.reader_model
        embedding_model = profile.embedding_model

    extraction_config = resolve_role_config(
        "extraction",
        model=extraction_model,
        base_url_env="RETRIEVAL_AGENT_BASE_URL",
        keys_env="RETRIEVAL_AGENT_API_KEYS",
        single_env="RETRIEVAL_AGENT_API_KEY",
        default_base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    reader_config = resolve_role_config(
        "reader",
        model=reader_model,
        base_url_env="READER_BASE_URL",
        keys_env="READER_API_KEYS",
        single_env="READER_API_KEY",
        default_base_url=extraction_config.base_url,
    )
    embedding_config = resolve_role_config(
        "embedding",
        model=embedding_model,
        base_url_env="EMBEDDING_BASE_URL",
        keys_env="EMBEDDING_API_KEYS",
        single_env="EMBEDDING_API_KEY",
        default_base_url=(
            os.environ.get("LME_EMBEDDING_BASE_URL") or extraction_config.base_url
        ),
    )

    extraction_client = create_openai_client(extraction_config)
    reader_client = create_openai_client(reader_config)
    embedding_client = create_openai_client(embedding_config)
    try:
        system = PropMemSystem(
            embedding_model=embedding_model,
            embedding_client=embedding_client,
            extraction_behavior=profile.extraction if profile else None,
            answer_behavior=profile.answer if profile else None,
            retrieval_config=retrieval_config,
        )
        ingest = system.ingest_conversation(conv, extraction_client, extraction_model)
        print(
            f"    Ingested: chunks={ingest['num_chunks']}, "
            f"propositions={ingest['num_propositions']}, "
            f"clusters={ingest.get('num_clusters', 0)}"
        )
        system.prime_query_embeddings(
            [qa.get("question", "") for qa in conv.get("qa", [])]
        )

        def answer_question(question: str) -> dict:
            return system.answer_question(question, reader_client, reader_model)

        return _qa_results(
            conv,
            answer_question,
            run_judge,
            category_names=category_names,
            judge_fn=judge_fn,
            answer_concurrency=reader_concurrency,
            judge_concurrency=judge_concurrency,
            on_result=on_result,
        )
    finally:
        extraction_client.close()
        reader_client.close()
        embedding_client.close()
