from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Simple role-based configuration for LLM usage across agents.
# You can override these via environment variables if needed.
ROLE_MODEL_ENV = {
    "schema_agent": "LLM_MODEL_SCHEMA",
    "mapper_agent": "LLM_MODEL_MAPPER",
    "schema_alignment": "LLM_MODEL_ALIGNMENT",
    "yarrrml_architect": "LLM_MODEL_YARRRML",
    "prefix_agent": "LLM_MODEL_YARRRML",
    "entity_builder": "LLM_MODEL_YARRRML",
    "relationship_linker": "LLM_MODEL_YARRRML",
    # experiment-only generators share the YARRRML generators' model and temperature
    "single_agent": "LLM_MODEL_YARRRML",
    "single_prompt_generator": "LLM_MODEL_YARRRML",
    "hofer_baseline": "LLM_MODEL_YARRRML",   # evaluation/hofer_baseline.py (matched model)
    "cq_validator": "LLM_MODEL_CQ",
    "refiner": "LLM_MODEL_REFINER",
}

ROLE_TEMPERATURE_ENV = {
    "schema_agent": "LLM_TEMP_SCHEMA",
    "mapper_agent": "LLM_TEMP_MAPPER",
    "schema_alignment": "LLM_TEMP_ALIGNMENT",
    "yarrrml_architect": "LLM_TEMP_YARRRML",
    "prefix_agent": "LLM_TEMP_YARRRML",
    "entity_builder": "LLM_TEMP_YARRRML",
    "relationship_linker": "LLM_TEMP_YARRRML",
    "single_agent": "LLM_TEMP_YARRRML",
    "single_prompt_generator": "LLM_TEMP_YARRRML",
    "hofer_baseline": "LLM_TEMP_YARRRML",
    "cq_validator": "LLM_TEMP_CQ",
    "refiner": "LLM_TEMP_REFINER",
}

# Sensible defaults if per-role env vars are not provided.
DEFAULT_MODEL = os.getenv("LLM_MODEL_DEFAULT", "qwen2.5-coder-14b-instruct")

DEFAULT_TEMPERATURES = {
    "schema_agent": 0.3,
    "mapper_agent": 0.3,
    "schema_alignment": 0.2,
    "yarrrml_architect": 0.3,
    "prefix_agent": 0.2,
    "entity_builder": 0.3,
    "relationship_linker": 0.3,
    "single_agent": 0.3,
    "single_prompt_generator": 0.3,
    "hofer_baseline": 0.3,
    "cq_validator": 0.2,
    "refiner": 0.2,
}

# ── Retry limits ─────────────────────────────────────────────────────────────
# Each cap controls how many times the pipeline will loop back to the
# YARRRML generator for a specific failure class before giving up.
# All values can be overridden via .env without touching the code.
#
#   RETRY_SYNTAX_MAX   – re-try after a YARRRML syntax error          (default 10)
#   RETRY_LOGIC_MAX    – re-try after a logic/structural error         (default  6)
#   RETRY_SHACL_MAX    – re-try after a SHACL constraint violation     (default  3)
#   RETRY_CQ_MAX       – re-try after SPARQL CQ failures              (default  3)
#
# Rule of thumb:
#   • small/simple datasets  → lower values (e.g. 3 / 3 / 2 / 2) to save time
#   • complex/large datasets → higher values (up to 15 / 10 / 5 / 5)
# ---------------------------------------------------------------------------

def _int_env(var: str, default: int) -> int:
    """Read an integer env var with a fallback default."""
    try:
        return int(os.getenv(var, str(default)))
    except (ValueError, TypeError):
        return default


RETRY_SYNTAX_MAX = _int_env("RETRY_SYNTAX_MAX", 10)
RETRY_LOGIC_MAX  = _int_env("RETRY_LOGIC_MAX",   6)
RETRY_SHACL_MAX  = _int_env("RETRY_SHACL_MAX",   3)
RETRY_CQ_MAX     = _int_env("RETRY_CQ_MAX",       3)
# A loop is "stuck" when a retry ends with exactly the same failures as the attempt before (same error
# signatures). Further retries then almost never help (the same prompt gives the same answer), so the loop
# stops after LOOP_STUCK_LIMIT identical repeats (1 = stop at the second identical failure; 0 = off).
LOOP_STUCK_LIMIT = _int_env("LOOP_STUCK_LIMIT",   1)

# ── Experiment switches (ablations + baselines) ─────────────────────────────
# All OFF by default: a normal run is the full Automap pipeline, unchanged.
# They exist only to produce the comparison runs for the paper. Read at call
# time (not import time), so evaluation/run_experiment.py can set them per run.
#
#   PIPELINE_MODE=full           (default) the multi-agent pipeline
#   PIPELINE_MODE=single_agent   baseline: ONE prompt writes the whole YARRRML from the raw
#                                inputs (no schema/mapper/alignment agents, no sub-agents);
#                                same validators, feedback, retry caps and deterministic repairs
#
#   NO_SCHEMA_ALIGNMENT=1  skip the schema-alignment agent (entity plan); mapper plan goes straight on
#   NO_CQ_GUIDANCE=1       CQs are not shown to the generation prompts
#   NO_CQ_FEEDBACK=1       CQs are still validated and reported, but failures never trigger a retry
#   NO_LOGIC_REFINER=1     skip the logic refiner (deterministic checks + LLM review); syntax -> KG
#   NO_DEEP_RETRY=1        CQ retries never re-enter schema alignment
#   NO_SUBAGENTS=1         prefix/entity/linker sub-agents replaced by one prompt (planning agents kept)
#   NO_VOCAB_CHECK=1       skip the ontology vocabulary check (VOCAB_ERROR) in the logic refiner
#   SINGLE_PASS=1          one generation, no retries; a mapping that fails the logic check is
#                          materialised anyway and evaluated as-is (a syntax failure ends the run)

ABLATION_FLAGS = ("NO_SCHEMA_ALIGNMENT", "NO_CQ_GUIDANCE", "NO_CQ_FEEDBACK", "NO_LOGIC_REFINER",
                  "NO_DEEP_RETRY", "NO_SUBAGENTS", "NO_VOCAB_CHECK", "SINGLE_PASS",
                  # experimental, off by default: the deterministic entity planner gets the ontology file itself.
                  # Historically it was handed the ontology scout's summary, found no classes and always fell
                  # back to the LLM planner (which is what all reported runs used).
                  "DETERMINISTIC_PLANNER")
PIPELINE_MODES = ("full", "single_agent")


def ablation(name: str) -> bool:
    """True when experiment switch `name` (one of ABLATION_FLAGS) is on."""
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def pipeline_mode() -> str:
    mode = os.getenv("PIPELINE_MODE", "full").strip().lower().replace("-", "_")
    if mode not in PIPELINE_MODES:
        raise ValueError(f"PIPELINE_MODE={mode!r}: expected one of {PIPELINE_MODES}")
    return mode


def experiment_config() -> dict:
    """The active mode + switches (stamped into run_manifest.json)."""
    return {"pipeline_mode": pipeline_mode(), **{f.lower(): ablation(f) for f in ABLATION_FLAGS}}


def guidance_cqs(state: dict) -> list:
    """CQs that may be shown to generation prompts (empty under NO_CQ_GUIDANCE)."""
    return [] if ablation("NO_CQ_GUIDANCE") else list(state.get("competency_questions") or [])

# Per-role timeout defaults (seconds).  Capped at 280s to stay under
# LM Studio's hard 300s server-side timeout.  Override globally with
# the LLM_TIMEOUT env var.
DEFAULT_TIMEOUTS = {
    "schema_agent": 120,
    "mapper_agent": 120,
    "schema_alignment": 280,
    "yarrrml_architect": 280,
    "prefix_agent": 120,
    "entity_builder": 280,
    "relationship_linker": 280,
    "single_agent": 280,
    "hofer_baseline": 280,
    "single_prompt_generator": 280,
    "cq_validator": 280,
    "refiner": 280,
}


def _resolve_model_for_role(role: str | None) -> str:
    """Return the model name for a given role, falling back to defaults.

    Priority:
    1. Role-specific env var (e.g. LLM_MODEL_YARRRML)
    2. COMET_MODEL (when LLM_PROVIDER is "comet")
    3. LLM_MODEL_DEFAULT
    4. Hard-coded DEFAULT_MODEL value
    """
    if role:
        model_env = ROLE_MODEL_ENV.get(role)
        if model_env:
            value = os.getenv(model_env)
            if value:
                return value
    # When using the Comet provider, COMET_MODEL overrides the default
    provider = os.getenv("LLM_PROVIDER", "lm_studio")
    if provider == "comet":
        comet_model = os.getenv("COMET_MODEL")
        if comet_model:
            return comet_model
    if provider in OPENAI_COMPAT_PROVIDERS:
        return os.getenv("LLM_MODEL") or OPENAI_COMPAT_PROVIDERS[provider][1] or DEFAULT_MODEL
    # Fallback to shared default
    return DEFAULT_MODEL


def _resolve_temperature_for_role(role: str | None) -> float:
    """Return the sampling temperature for a role, with a safe default."""
    if role:
        temp_env = ROLE_TEMPERATURE_ENV.get(role)
        if temp_env and os.getenv(temp_env) is not None:
            try:
                return float(os.getenv(temp_env))
            except ValueError:
                # If misconfigured, fall back to code defaults
                pass
        if role in DEFAULT_TEMPERATURES:
            return DEFAULT_TEMPERATURES[role]
    # Global fallback
    return 0.3


# Any OpenAI-compatible API: name -> (default base URL, default model). Set LLM_API_KEY (and LLM_BASE_URL /
# LLM_MODEL to override). "modelscope" = Alibaba ModelScope API-Inference (free tier, daily request limit).
OPENAI_COMPAT_PROVIDERS = {
    "modelscope":    ("https://api-inference.modelscope.cn/v1", "Qwen/Qwen3.5-27B"),
    "openrouter":    ("https://openrouter.ai/api/v1", "qwen/qwen3.8-27b"),
    "openai_compat": ("", ""),
}


def thinking_budget() -> int:
    """Reasoning-token budget per call (LLM_THINKING_BUDGET; default 8000 on hosted OpenAI-compatible providers,
    off elsewhere). 0 = no budget sent."""
    default = 8000 if os.getenv("LLM_PROVIDER", "lm_studio") in OPENAI_COMPAT_PROVIDERS else 0
    return _int_env("LLM_THINKING_BUDGET", default)


def provider_base_url() -> str | None:
    """Base URL of the configured provider (recorded in the run manifest)."""
    provider = os.getenv("LLM_PROVIDER", "lm_studio")
    if provider == "comet":
        return "https://api.cometapi.com/v1"
    if provider in OPENAI_COMPAT_PROVIDERS:
        return os.getenv("LLM_BASE_URL") or OPENAI_COMPAT_PROVIDERS[provider][0]
    return os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")


def get_llm(role: str | None = None):
    """Factory for creating a ChatOpenAI client.

    The ``role`` argument lets different agents use different models or
    temperatures while sharing the same provider.

    Fixed temperatures are used per role — no dynamic retry-based
    temperature changes.  Low temperatures ensure local LLMs follow
    the one-shot YARRRML examples precisely.

    Roles currently used:
      - "schema_agent"
      - "mapper_agent"
      - "prefix_agent"
      - "entity_builder"
      - "relationship_linker"
      - "refiner"
    """
    provider = os.getenv("LLM_PROVIDER", "lm_studio")

    model_name = _resolve_model_for_role(role)
    temperature = _resolve_temperature_for_role(role)

    # Per-role timeout: env override → role default → global fallback
    global_timeout = float(os.getenv("LLM_TIMEOUT", "0"))
    role_timeout = DEFAULT_TIMEOUTS.get(role, 300) if role else 300
    if provider in OPENAI_COMPAT_PROVIDERS:
        # free hosted endpoints generate ~40 tokens/s with Qwen3 thinking: a reply up to LLM_MAX_TOKENS
        # (16k) needs ~400 s, so the per-role limits tuned for faster providers would cut normal calls off
        role_timeout = max(role_timeout, 600)
    timeout = global_timeout if global_timeout > 0 else role_timeout

    # ── Build the ChatOpenAI instance per provider ───────────────

    def _build_client(base_url: str, api_key: str, model: str) -> ChatOpenAI:
        """Shared constructor. Every client logs its calls to <run_dir>/telemetry/llm_calls.jsonl."""
        from config.telemetry import llm_callbacks

        extra: dict = {}
        seed = os.getenv("LLM_SEED")
        if seed not in (None, ""):
            extra["seed"] = int(seed)
        # Cap on output tokens (reasoning included): stops runaway generations (one linker call produced 82k
        # tokens / 18 min on GTFS) without touching normal calls (largest seen: ~13k). 0 = no cap.
        max_tokens = _int_env("LLM_MAX_TOKENS", 16000)   # largest useful reply seen ~13k; loops ran to 32k
        if max_tokens > 0:
            extra["max_tokens"] = max_tokens
        # Provider-specific request options as JSON, e.g. LLM_EXTRA_BODY='{"enable_thinking": false}' to switch
        # off long "thinking" on Qwen3-style models where the provider supports it. Not set by default.
        body: dict = {}
        budget = thinking_budget()
        openrouter = "openrouter.ai" in base_url
        if budget > 0:
            # Qwen3 "thinking" otherwise runs until max_tokens and leaves no room for the answer (seen with
            # Qwen3.8 on ModelScope: 16k reasoning tokens, empty reply); the budget forces an answer after it
            if openrouter:
                body["reasoning"] = {"max_tokens": budget}
            else:
                body.update({"enable_thinking": True, "thinking_budget": budget})
        if openrouter:
            # OpenRouter routes each call to one of many hosts, some serving 4-bit variants of the model: keep one
            # precision for every call (OPENROUTER_QUANT, default fp8), cheapest host first, never other variants
            body["provider"] = {"quantizations": [os.getenv("OPENROUTER_QUANT", "fp8")], "sort": "price"}
        extra_body = os.getenv("LLM_EXTRA_BODY", "").strip()
        if extra_body:
            import json as _json
            try:
                body.update(_json.loads(extra_body))
            except ValueError:
                print(f"  [WARN] LLM_EXTRA_BODY is not valid JSON, ignored: {extra_body[:80]}")
        if body:
            extra["extra_body"] = body
        # The OpenAI client retries timeouts, 429 and 5xx itself; a timed-out call is regenerated from scratch,
        # so keep this small. Longer waits (rate limits, dropped connections) are handled by the node retry
        # policy in graph/workflow.py.
        extra["max_retries"] = _int_env("LLM_CLIENT_RETRIES", 2)
        # Stream every call (LLM_STREAMING=1; default on for hosted OpenAI-compatible providers): their gateways
        # cut non-streamed requests after a few minutes (ModelScope: 504 at ~360 s), and a long thinking reply
        # takes longer than that. Streaming keeps the connection busy; the reply and token usage are unchanged.
        if os.getenv("LLM_STREAMING", "1" if provider in OPENAI_COMPAT_PROVIDERS else "0") == "1":
            extra["streaming"] = True
        return ChatOpenAI(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            timeout=timeout,
            # token usage is also reported for streamed calls (the refiner streams)
            stream_usage=os.getenv("LLM_STREAM_USAGE", "1") != "0",
            callbacks=llm_callbacks(role, model, temperature),
            **extra,
        )

    if provider == "lm_studio":
        lm_url = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")
        base_url = lm_url.replace("/chat/completions", "")
        if not base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"

        return _build_client(base_url, "lm-studio", model_name)

    elif provider == "comet":
        return _build_client(
            "https://api.cometapi.com/v1",
            os.getenv("COMET_API_KEY", ""),
            model_name,
        )

    elif provider in OPENAI_COMPAT_PROVIDERS:
        base_url = provider_base_url()
        if not base_url:
            raise ValueError(f"LLM_PROVIDER={provider} needs LLM_BASE_URL")
        return _build_client(base_url, os.getenv("LLM_API_KEY", ""), model_name)

    # Fallback: lm_studio-style configuration
    lm_url = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")
    base_url = lm_url.replace("/chat/completions", "")
    if not base_url.rstrip("/").endswith("/v1"):
        base_url = base_url.rstrip("/") + "/v1"

    return _build_client(base_url, "lm-studio", model_name)


def get_llm_with_retry(role: str | None = None, max_retries: int = 2):
    """Return an LLM client wrapped with retry logic.

    Uses LangChain's ``with_retry`` to automatically retry on transient
    failures (timeouts, connection errors, server errors) with exponential
    backoff.  Falls back to the standard ``get_llm()`` client.

    Parameters
    ----------
    role : str | None
        Agent role (same as ``get_llm``).
    max_retries : int
        Maximum number of retry attempts (default 2 — total 3 calls).
    """
    import openai

    llm = get_llm(role=role)
    return llm.with_retry(
        retry_if_exception_type=(
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.InternalServerError,
        ),
        stop_after_attempt=max_retries,
        wait_exponential_jitter=True,
    )


def get_llm_metadata() -> dict:
    """Return a snapshot of every agent's resolved model + temperature.

    Useful for stamping eval_metrics.json so you can trace which
    configuration produced which results.

    Returns
    -------
    dict – keys like ``provider``, ``default_model``,
           ``schema_agent_model``, ``schema_agent_temperature``, etc.
    """
    provider = os.getenv("LLM_PROVIDER", "lm_studio")
    roles = [
        "schema_agent", "mapper_agent", "schema_alignment",
        "prefix_agent", "entity_builder", "relationship_linker",
        "cq_validator", "refiner",
    ]
    mode = pipeline_mode()
    if mode == "single_agent":
        roles = ["single_agent", "cq_validator", "refiner"]
    elif ablation("NO_SUBAGENTS"):
        roles = [r for r in roles if r not in ("prefix_agent", "entity_builder", "relationship_linker")]
        roles.append("single_prompt_generator")

    # Determine the effective default model (accounts for COMET_MODEL)
    effective_default = _resolve_model_for_role(None)

    meta: dict = {
        "llm_provider": provider,
        "llm_default_model": effective_default,
    }
    if provider == "comet" and os.getenv("COMET_MODEL"):
        meta["comet_model"] = os.getenv("COMET_MODEL")

    for role in roles:
        meta[f"{role}_model"] = _resolve_model_for_role(role)
        meta[f"{role}_temperature"] = _resolve_temperature_for_role(role)

    return meta
