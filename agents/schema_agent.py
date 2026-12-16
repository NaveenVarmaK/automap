from config.settings import get_llm
from langchain_core.messages import SystemMessage, HumanMessage

# ── Static system prompt (cached by llama.cpp across calls) ──
_SYSTEM_PROMPT = """Analyze a CSV structure.

1. Identify the main entity type this data describes.
2. For each column, provide a brief description of what it represents
   (data type, likely meaning, relationship to other columns).
3. Identify which column(s) serve as unique identifiers (primary keys).
4. Note any columns that appear to be foreign keys or references to
   other entities.
"""


def call_schema_llm(schema_data: dict):
    llm = get_llm(role="schema_agent")

    if schema_data.get("structure"):  # JSON / XML input: logical sources instead of flat columns
        human_prompt = f"""{schema_data['structure']}

This is a nested {schema_data.get('input_format', 'JSON/XML').upper()} file split into the logical sources above
(not a CSV). Analyze it the same way: per source, the entity it describes, the meaning of each field,
identifiers, and how the sources relate (child sources are nested inside their parent).
"""
    else:
        source = f"Source file: {schema_data['source_file']}\n" if schema_data.get("source_file") else ""
        human_prompt = f"""{source}Columns: {schema_data['columns']}
Sample Data: {schema_data['sample']}

Analyze this CSV structure now.
"""

    response = llm.invoke([
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ])
    return response.content
