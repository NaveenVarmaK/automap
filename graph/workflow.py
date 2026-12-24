from langgraph.graph import StateGraph, END
from data.checkpoints import AgentState
from graph.nodes import (
    schema_agent_node,
    ontology_scout_node,
    mapper_agent_node,
    schema_alignment_node,
    yarrrml_coordinator_node,
    validation_node,
    refiner_agent_node,
    kg_generation_node,
    sparql_cq_validator_node,
    generate_cqs_node,
    shacl_validation_node,
)
from langgraph.checkpoint.memory import MemorySaver
from config.settings import (
    RETRY_SYNTAX_MAX, RETRY_LOGIC_MAX, RETRY_SHACL_MAX, RETRY_CQ_MAX, LOOP_STUCK_LIMIT, ablation, pipeline_mode,
)
from config.telemetry import instrument_node
import os


def _track_progress(name, fn):
    """Wrap a validator node: remember its failure signatures and count identical consecutive failures."""
    from config.telemetry import LAYER_OF_NODE, failure_signature
    if name not in LAYER_OF_NODE:
        return fn

    def wrapped(state):
        out = fn(state)
        if not isinstance(out, dict):
            return out
        layer, passed, sigs = failure_signature(name, out)
        if layer is None or passed is None:
            return out
        fails = dict(state.get("fail_signatures") or {})
        counts = dict(state.get("stuck_counts") or {})
        if passed:
            fails.pop(layer, None)
            counts[layer] = 0
        else:
            previous = fails.get(layer)
            same = bool(sigs) and previous is not None and set(previous) == set(sigs)
            counts[layer] = counts.get(layer, 0) + 1 if same else 0
            fails[layer] = sorted(sigs)
        return {**out, "fail_signatures": fails, "stuck_counts": counts}

    wrapped.__name__ = getattr(fn, "__name__", name)
    return wrapped


def _is_network_error(exc: BaseException) -> bool:
    """Timeouts / dropped connections to the LLM provider (worth retrying); never logic errors."""
    names = {type(e).__name__ for e in (exc, exc.__cause__, exc.__context__) if e is not None}
    return bool(names & {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout", "TimeoutException",
                         "APITimeoutError", "APIConnectionError", "RemoteProtocolError", "ReadError",
                         "ConnectError", "InternalServerError", "ServiceUnavailableError",
                         "RateLimitError"}) \
        or "timed out" in str(exc).lower()


def _network_retry():
    from langgraph.types import RetryPolicy
    import os
    return RetryPolicy(max_attempts=int(os.getenv("NODE_NETWORK_RETRIES", "3")), initial_interval=10.0,
                       backoff_factor=2.0, retry_on=_is_network_error)


def build_rml_graph():
    """Build the pipeline graph.

    With no experiment switches set (the default) this is the full Automap pipeline. The switches in
    config/settings.py only change routing decisions, and PIPELINE_MODE=single_agent builds the
    single-agent baseline graph (no mapper / alignment agents; generation done by one prompt).
    """
    single_agent = pipeline_mode() == "single_agent"
    workflow = StateGraph(AgentState)

    def add_node(name, fn):
        fn = _track_progress(name, fn)
        # every node is timed and its LLM calls / validation verdicts logged (config/telemetry.py);
        # a network timeout or dropped connection to the LLM provider re-runs the node instead of
        # crashing the whole run (a long batch will meet such errors)
        workflow.add_node(name, instrument_node(name, fn), retry_policy=_network_retry())

    # Node Definitions
    add_node("analyze_schema", schema_agent_node)
    add_node("scout_ontology", ontology_scout_node)
    if not single_agent:
        add_node("map_semantics", mapper_agent_node)
        add_node("align_schema", schema_alignment_node)
    add_node("generate_cqs", generate_cqs_node)
    add_node("generate_yarrrml", yarrrml_coordinator_node)
    add_node("validate_yarrrml", validation_node)
    add_node("refine_logic", refiner_agent_node)
    add_node("generate_kg", kg_generation_node)
    add_node("shacl_validate", shacl_validation_node)
    # Deterministic SPARQL-based CQ validation on the materialized KG
    add_node("sparql_validate_cqs", sparql_cq_validator_node)

    def stuck(state, layer):
        if LOOP_STUCK_LIMIT <= 0:
            return False
        if (state.get("stuck_counts") or {}).get(layer, 0) >= LOOP_STUCK_LIMIT:
            print(f"    [Loop] {layer}: the same failure as the previous attempt — further retries would "
                  f"repeat it, stopping this loop")
            return True
        return False

    # --- Routing Functions ---
    # Switches are read on every decision, so a batch runner can change them between runs.
    def syntax_check_routing(state):
        feedback = state.get("feedback", "")
        retries = state.get("retry_count", 0)
        if "SYNTAX_ERROR" in feedback:
            # SINGLE_PASS: nothing translatable to materialise -> the run ends without a KG
            if ablation("SINGLE_PASS") or retries >= RETRY_SYNTAX_MAX or stuck(state, "syntax"):
                return END      # a KG produced earlier in the run (if any) is kept and evaluated
            return "generate_yarrrml"
        return "generate_kg" if ablation("NO_LOGIC_REFINER") else "refine_logic"

    def logic_check_routing(state):
        feedback = state.get("feedback", "")
        retries = state.get("retry_count", 0)
        if "LOGIC_ERROR" in feedback:
            if ablation("SINGLE_PASS"):
                return "generate_kg"  # no repair: materialise what was generated and evaluate it
            if retries >= RETRY_LOGIC_MAX or stuck(state, "logic"):
                # budget spent or no progress: materialise the current mapping rather than ending without a
                # KG; when a KG already exists from an earlier attempt, keep that one
                return END if state.get("rdf_output") else "generate_kg"
            return "generate_yarrrml"
        return "generate_kg"

    def shacl_routing(state):
        """Route after SHACL validation.

        - If --shacl was not requested (shacl_enabled=False), pass through immediately.
        - On violations (SHACL_ERROR), retry YARRRML generation (capped via retry_count).
        - On SHACL_PASSED or SHACL_SKIP, continue to SPARQL CQ validation.
        """
        fb = state.get("feedback", "")
        retries = state.get("retry_count", 0)
        if "SHACL_ERROR" in fb:
            if ablation("SINGLE_PASS") or retries >= RETRY_SHACL_MAX or stuck(state, "shacl"):
                # Retry cap reached (or no retries allowed) — accept current KG and move on
                return "sparql_validate_cqs"
            return "generate_yarrrml"
        return "sparql_validate_cqs"

    def sparql_cq_routing(state):
        """Route after SPARQL-based CQ validation on the materialized KG."""
        feedback = state.get("feedback", "")
        cq_sparql_retries = state.get("cq_sparql_retry_count", 0)

        if "CQ_SPARQL_ERROR" in feedback:
            if ablation("SINGLE_PASS") or ablation("NO_CQ_FEEDBACK"):
                # CQs were validated and reported, but failures do not trigger a retry
                return END
            if stuck(state, "cq"):
                return END      # the same CQs fail as before: accept the current KG
            if cq_sparql_retries >= RETRY_CQ_MAX:
                print(
                    f"    [SPARQL CQ Validator] Retry cap ({RETRY_CQ_MAX}) reached "
                    "— accepting current KG."
                )
                return END
            deep_retry_possible = not (single_agent or ablation("NO_DEEP_RETRY")
                                       or ablation("NO_SCHEMA_ALIGNMENT"))
            if cq_sparql_retries >= 2 and deep_retry_possible:
                # Deep retry — rebuild entity plan from scratch
                return "align_schema"
            # Standard retry — re-generate YARRRML with structured SPARQL feedback
            return "generate_yarrrml"

        # CQ_SPARQL_PASSED or no CQs → done
        return END

    # --- Connections ---
    workflow.set_entry_point("analyze_schema")
    workflow.add_edge("analyze_schema", "scout_ontology")
    if single_agent:
        # baseline: deterministic profile + ontology context -> CQs (input) -> one generation prompt
        workflow.add_edge("scout_ontology", "generate_cqs")
    else:
        workflow.add_edge("scout_ontology", "map_semantics")
        workflow.add_edge("map_semantics", "align_schema")
        workflow.add_edge("align_schema", "generate_cqs")
    workflow.add_edge("generate_cqs", "generate_yarrrml")
    workflow.add_edge("generate_yarrrml", "validate_yarrrml")

    workflow.add_conditional_edges(
        "validate_yarrrml",
        syntax_check_routing,
        {"generate_yarrrml": "generate_yarrrml", "refine_logic": "refine_logic",
         "generate_kg": "generate_kg", "__end__": END}
    )

    workflow.add_conditional_edges(
        "refine_logic",
        logic_check_routing,
        {"generate_yarrrml": "generate_yarrrml", "generate_kg": "generate_kg", "__end__": END}
    )

    # After KG generation → SHACL validation (zero-cost passthrough when --shacl not set)
    workflow.add_edge("generate_kg", "shacl_validate")

    workflow.add_conditional_edges(
        "shacl_validate",
        shacl_routing,
        {
            "generate_yarrrml": "generate_yarrrml",
            "sparql_validate_cqs": "sparql_validate_cqs",
        }
    )

    cq_targets = {"generate_yarrrml": "generate_yarrrml", "__end__": END}
    if not single_agent:
        cq_targets["align_schema"] = "align_schema"
    workflow.add_conditional_edges("sparql_validate_cqs", sparql_cq_routing, cq_targets)

    return workflow.compile(checkpointer=MemorySaver())
