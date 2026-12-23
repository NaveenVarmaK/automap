"""
Single-prompt YARRRML generator — used only for experiments (see config/settings.py switches).

    PIPELINE_MODE=single_agent   use_plan=False: one prompt goes from the raw inputs (deterministic data
                                 profile, ontology context, CQs) to a complete YARRRML document. This is the
                                 single-agent baseline: no schema / mapper / alignment agents, no sub-agents.
    NO_SUBAGENTS=1               use_plan=True: same single prompt, but it also receives the planning agents'
                                 outputs (schema analysis, mapping plan, entity plan). Isolates the value of
                                 splitting generation into prefix / entity / linker sub-agents.

Fairness: the prompt uses the SAME dataset-agnostic one-shot example and rules as the sub-agents
(config/yarrrml_examples.py), the same structured-output path, and its output goes through the same
deterministic repairs (yarrrml_coordinator steps 5-9 + node post-processing), validators and retry loop.
On a retry it gets the validator feedback plus its previous attempt.
"""

from __future__ import annotations

import os

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import get_llm, guidance_cqs
from config.structured_output import YarrrmlOutput, structured_output_enabled, yarrrml_to_yaml
from config.yarrrml_examples import EXAMPLE_FOR_YARRRML_ARCHITECT

MAX_ONTOLOGY = 4000      # same ontology budget as the entity builder
MAX_PLAN = 2000          # same mapping-plan budget as the entity builder
MAX_FEEDBACK = 3000
MAX_PREVIOUS = 6000

_SYSTEM_PROMPT = f"""{EXAMPLE_FOR_YARRRML_ARCHITECT}

You write a COMPLETE YARRRML mapping document in one go: a `prefixes:` block and a `mappings:` block.

Your job covers everything:
1. Decide which entities the data describes (one mapping per entity type; a separate mapping for every
   entity that a foreign-key / identifier column refers to).
2. Pick classes and properties from the ONTOLOGY CONTEXT (do not invent ontology terms when a suitable one
   exists; declare every prefix you use).
3. Give every mapping a subject URI template built from a unique identifier field.
4. Map every data field to a property with the right xsd datatype (3-item entry) or IRI (2-item entry).
5. Link related entities with object properties via URI templates (`[pred, prefix:Class/$(fk)~iri]`).

Output only the YARRRML document (no markdown fences, no commentary).
"""


def _strip_fences(text: str) -> str:
    if "```" not in text:
        return text.strip()
    for part in text.split("```"):
        if "mappings:" in part:
            text = part
            break
    lines = text.splitlines()
    if lines and lines[0].strip().lower() in ("yaml", "yml"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def _cap(text: str, n: int) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[:n] + "\n... (truncated)"


def _ontology(state: dict) -> str:
    from tools.ontology_context import ontology_for_prompt
    text = str(state.get("ontology_info", {}).get("raw", "") or "")
    return ontology_for_prompt(state, text, MAX_ONTOLOGY, "single_agent", suffix="\n... (truncated)")


def _data_section(state: dict) -> str:
    """Deterministic facts about the input (the same profile every condition receives)."""
    from tools.source_profiler import is_nested, nested_mapping_guide, profile_from_state

    raw = state.get("schema_info", {}).get("raw", {}) or {}
    path = state["csv_path"]
    if is_nested(state):
        profile = profile_from_state(state)
        from tools.source_profiler import source_key_hint
        keys = [f"  - source {s.id}: {source_key_hint(s)}" for s in (profile.sources if profile else [])]
        return (f"### DATA (nested {state.get('input_format', '').upper()} file "
                f"'{os.path.basename(path)}') — only use the fields listed below:\n"
                f"{raw.get('structure', '')}\n\n{nested_mapping_guide(profile)}\n\n"
                "### IDENTIFIER FIELDS PER SOURCE (unique per record):\n" + "\n".join(keys) + "\n"
                "Each mapping's `sources:` line MUST be the `sources line` of the source it iterates over.")
    cols = raw.get("columns", [])
    sample = raw.get("sample", "")
    unique = raw.get("unique_columns", [])
    return ("### DATA (CSV) — only use these columns, spelled exactly:\n"
            + "\n".join(f"  - {c}" for c in cols)
            + f"\nColumns with a unique value per row (usable as identifiers): {unique or 'none'}\n"
            f"Sample rows:\n{_cap(sample, 2500)}\n"
            f"Every mapping's source line is exactly: - [{path}~csv]")


def _base_uri_section(state: dict) -> str:
    base = state.get("base_uri") or ""
    if not base or (base.rstrip("/") == "http://example.org" and not state.get("base_uri_explicit")):
        return ""
    if not base.startswith(("http://", "https://", "urn:")):
        base = "http://" + base
    return (f"### BASE URI\nAll subject URI templates (s:) live under {base} — declare a prefix for it and use "
            f"it in every s: template. Predicates still come from the ontology.\n")


def _plan_section(state: dict) -> str:
    analysis = state.get("schema_info", {}).get("analysis", "")
    plan = state.get("mapping_plan", {}).get("analysis", "")
    alignment = state.get("schema_alignment", {}) or {}
    out = []
    if analysis:
        out.append(f"### SCHEMA ANALYSIS (from the schema agent)\n{_cap(analysis, MAX_PLAN)}")
    if plan:
        out.append(f"### MAPPING PLAN (from the semantic mapper)\n{_cap(plan, MAX_PLAN)}")
    if alignment.get("entity_plan"):
        kind = "MULTI-NODE (separate mappings per entity)" if alignment.get("multi_node") else "FLAT"
        out.append(f"### ENTITY PLAN (from schema alignment; follow it) — {kind}\n{alignment['entity_plan']}")
    return "\n\n".join(out)


def _retry_section(state: dict) -> str:
    feedback = str(state.get("feedback", "") or "")
    if not feedback or "PASSED" in feedback or feedback.strip() == "APPROVED":
        return ""
    previous = state.get("yarrrml_output", "")
    return (f"### YOUR PREVIOUS ATTEMPT FAILED VALIDATION — fix ALL problems below and output the full "
            f"corrected document.\nValidator feedback:\n{_cap(feedback, MAX_FEEDBACK)}\n\n"
            + (f"Previous attempt:\n{_cap(previous, MAX_PREVIOUS)}\n" if previous else ""))


def build_prompt(state: dict, use_plan: bool) -> list:
    cqs = guidance_cqs(state)
    cq_section = ("### COMPETENCY QUESTIONS (the KG must be able to answer all of these):\n"
                  + "\n".join(f"  - {q}" for q in cqs)) if cqs else ""
    parts = [
        _base_uri_section(state),
        _data_section(state),
        _plan_section(state) if use_plan else "",
        cq_section,
        f"### ONTOLOGY CONTEXT\n{_ontology(state)}",
        _retry_section(state),
        "Write the complete YARRRML document now.",
    ]
    return [SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(p for p in parts if p))]


def call_single_agent(state: dict, use_plan: bool = False) -> str:
    """Return a complete YARRRML document (prefixes + mappings) from one prompt."""
    role = "single_agent" if not use_plan else "single_prompt_generator"
    llm = get_llm(role=role)
    messages = build_prompt(state, use_plan)

    if structured_output_enabled():
        try:
            result: YarrrmlOutput = llm.with_structured_output(YarrrmlOutput).invoke(messages)
            return yarrrml_to_yaml(result)
        except Exception as exc:
            print(f"    [SingleAgent] Structured output failed ({type(exc).__name__}: {exc}), "
                  f"falling back to free text")

    text = ""
    for chunk in llm.stream(messages):
        text += chunk.content
    from config.llm_output import extract_block
    text = _strip_fences(extract_block(text, ("prefixes:", "mappings:"), "SingleAgent"))
    if "mappings:" not in text:
        # same answer-only re-ask as Automap's entity agent (agents/entity_agent.py), so both get the same
        # recovery from replies that contain only reasoning
        print("    [SingleAgent] Reply contained no YARRRML; asking once more for the document only")
        reask = messages + [HumanMessage(content=(
            "Your previous reply did not contain the YARRRML. Output ONLY the complete YARRRML document now: "
            "start with `prefixes:`, then `mappings:`; no reasoning, no explanation, no markdown fences."))]
        text = ""
        try:
            for chunk in llm.bind(max_tokens=int(os.getenv("REASK_MAX_TOKENS", "12000"))).stream(reask):
                text += chunk.content
        except Exception as exc:
            print(f"    [SingleAgent] Re-ask failed: {type(exc).__name__}: {exc}")
        text = _strip_fences(extract_block(text, ("prefixes:", "mappings:"), "SingleAgent"))
    if "mappings:" in text and not text.lstrip().startswith(("prefixes:", "mappings:")):
        text = text[text.find("prefixes:") if "prefixes:" in text else text.find("mappings:"):]
    return text
