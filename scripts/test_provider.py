"""
scripts/test_provider.py — one cheap call to the configured LLM provider (reads .env), before a batch.

    uv run python scripts/test_provider.py            # as configured
    uv run python scripts/test_provider.py --stream   # the same call streamed (LLM_STREAMING=1)
Prints the model, latency, token usage, and whether the reply leaked "thinking" text.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

if "--stream" in sys.argv:
    os.environ["LLM_STREAMING"] = "1"
os.environ.setdefault("TELEMETRY", "0")

from config import settings  # noqa: E402  (loads .env)

provider = os.getenv("LLM_PROVIDER", "lm_studio")
print(f"provider={provider}  url={settings.provider_base_url()}  model={settings._resolve_model_for_role('mapper_agent')}")
print(f"api key set: {bool(os.getenv('LLM_API_KEY') or os.getenv('COMET_API_KEY'))}  "
      f"streaming={settings.get_llm('mapper_agent').streaming}  extra_body={os.getenv('LLM_EXTRA_BODY') or '-'}")
llm = settings.get_llm("mapper_agent")
prompt = ("Map the CSV column `amt` (transaction amount, e.g. 12.50) to one property of this ontology: "
          "ex:amount (xsd:decimal), ex:city (xsd:string). Answer with exactly one line: <column> -> <property>")
t = time.time()
try:
    reply = llm.invoke(prompt)
except Exception as e:
    print(f"\nFAILED after {time.time() - t:.1f}s: {type(e).__name__}: {str(e)[:600]}")
    sys.exit(1)
text = reply.content if isinstance(reply.content, str) else str(reply.content)
usage = getattr(reply, "usage_metadata", None) or (reply.response_metadata or {}).get("token_usage")
print(f"\nOK in {time.time() - t:.1f}s   usage: {usage}")
print("reply (first 400 chars):\n" + text[:400])
leak = any(k in text.lower() for k in ("thinking process", "<think>", "analyze the request"))
print("\nthinking text inside the answer:", "YES (handled by the leak extraction, but costs tokens)" if leak else "no")
