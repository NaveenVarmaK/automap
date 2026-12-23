"""
config/llm_output.py
====================
Recover the answer when a reasoning model's "thinking" leaks into the reply text.

Reasoning models (e.g. Qwen3.5 behind some OpenAI-compatible providers) normally return their reasoning in a
separate channel. Sometimes the provider puts it in the reply instead:

    Thinking Process:
    1.  **Analyze the Request:** ... (often quotes the prompt, including `mappings:`, ADD_TO, numbered lists)
    ...
    ```yaml
    mappings:            <- the actual answer
      ...
    ```

Parsers that take the first match then pick up the reasoning, and every retry fails the same way.
These helpers act ONLY when a leak is detected (`<think>` tags, or a reply that starts with a reasoning
header); a clean reply is returned unchanged, so behaviour with well-behaved providers is identical.
Provider-, model- and dataset-agnostic: they rely on the answer formats our prompts ask for.
"""

from __future__ import annotations

import os
import re
import textwrap

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_LEAK_HEADER = re.compile(r"^\s*(?:<think>|\**\s*thinking(?: process)?\s*:?\**|here'?s a thinking process|"
                          r"\**\s*(?:reasoning|analysis)\s*:\**\s*$)", re.I | re.M)
_FENCE = re.compile(r"```[ \t]*([\w-]*)[ \t]*\n(.*?)```", re.S)

LEAKS_SEEN = 0  # replies repaired in this process (reported once per run by the caller if wanted)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks and anything before a dangling </think>."""
    text = _THINK_BLOCK.sub("", text or "")
    if re.search(r"</think>", text, re.I):
        text = re.split(r"</think>", text, flags=re.I)[-1]
    return text


def reasoning_leaked(text: str) -> bool:
    text = text or ""
    if re.search(r"</?think>", text, re.I):
        return True
    head = text.lstrip()[:200]
    return bool(_LEAK_HEADER.match(head))


def _note_leak(where: str, text: str = "") -> None:
    global LEAKS_SEEN
    LEAKS_SEEN += 1
    print(f"    [{where}] model reasoning leaked into the reply; using the final answer block")
    _save_raw(where, text)


def _save_raw(where: str, text: str) -> None:
    """Keep the raw leaked reply in <run_dir>/debug/ so a failed extraction can be inspected."""
    if not text:
        return
    try:
        from config import telemetry
        run_dir = (getattr(telemetry, "_run", {}) or {}).get("dir")
        if not run_dir:
            return
        d = os.path.join(run_dir, "debug")
        os.makedirs(d, exist_ok=True)
        name = re.sub(r"\W+", "_", where).strip("_").lower() or "llm"
        with open(os.path.join(d, f"leaked_{name}_{LEAKS_SEEN}.md"), "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass


def extract_block(text: str, markers: tuple[str, ...], where: str = "LLM") -> str:
    """Answer that starts with one of `markers` at column 0 (e.g. 'mappings:', 'prefixes:', 'ADD_TO').

    Clean reply -> unchanged. Leaked reply -> the LAST fenced block containing a marker line, else the text
    from the LAST marker line at column 0 to the end, else '' (so the caller's validation retries)."""
    if not reasoning_leaked(text):
        return text
    _note_leak(where, text)
    text = strip_think_tags(text)
    if not reasoning_leaked(text) and not text.lstrip().lower().startswith("thinking"):
        return text  # only <think> tags, now removed
    marker_line = re.compile(r"^(?:" + "|".join(re.escape(m) for m in markers) + r")", re.M)
    fenced = [body for _, body in _FENCE.findall(text) if marker_line.search(body)]
    if fenced:
        return fenced[-1].strip()
    starts = [m.start() for m in marker_line.finditer(text)]
    if not starts:
        # indented answer (e.g. written inside a numbered reasoning step): the last indented marker line and
        # the lines below it that are indented at least as deeply, de-indented
        indented = _last_indented_block(text, markers)
        if indented:
            return indented
        # no marker line: the last code block is still the most likely answer (validation judges it)
        blocks = [body for _, body in _FENCE.findall(text)]
        return blocks[-1].strip() if blocks else ""
    # the final answer begins at the first marker line of the last answer region (several ADD_TO blocks
    # in a row belong to one answer; reasoning prose in between ends the region)
    return text[_answer_start(text, starts):].strip()


def _last_indented_block(text: str, markers: tuple[str, ...]) -> str:
    lines = text.split("\n")
    pat = re.compile(r"^([ \t]+)(?:" + "|".join(re.escape(m) for m in markers) + r")")
    hits = [i for i, l in enumerate(lines) if pat.match(l)]
    if not hits:
        return ""
    # first marker of the last group of marker lines (prefixes: ... mappings: belong to one answer)
    i = hits[-1]
    for h in reversed(hits[:-1]):
        between = lines[h + 1:i]
        ind = len(pat.match(lines[h]).group(1))
        if all(not l.strip() or len(l) - len(l.lstrip()) >= ind for l in between):
            i = h
        else:
            break
    ind = len(pat.match(lines[i]).group(1))
    block = [lines[i]]
    for l in lines[i + 1:]:
        if l.strip() and len(l) - len(l.lstrip()) < ind:
            break
        block.append(l)
    return textwrap.dedent("\n".join(block)).strip()


def _answer_start(text: str, starts: list[int]) -> int:
    """Earliest marker position such that no reasoning prose sits between it and the end.

    Reasoning prose = a line that starts with '*', a digit + '.', or 'Wait'/'Let'/'Okay' at column 0 or
    indented bullets, which our answer formats never contain at column 0."""
    prose = re.compile(r"^(?:\s*[*•]\s|\d+\.\s+\*\*|(?:Wait|Let'?s|Okay|Actually|Final|Note)\b)", re.M)
    best = starts[-1]
    for s in reversed(starts[:-1]):
        if prose.search(text[s:best]):
            break
        best = s
    return best


def extract_last_json(text: str, where: str = "LLM") -> str:
    """Clean reply -> unchanged. Leaked reply -> the last JSON object in it (reasoning often quotes examples
    or drafts first), or the last fenced block holding one."""
    if not reasoning_leaked(text):
        return text
    _note_leak(where, text)
    text = strip_think_tags(text)
    fenced = [b for _, b in _FENCE.findall(text) if "{" in b]
    if fenced:
        return fenced[-1].strip()
    import json
    last, i = None, text.find("{")
    while i != -1:
        depth, in_str, esc = 0, False, False
        for j in range(i, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        json.loads(text[i:j + 1])
                        last = (i, j + 1)
                    except ValueError:
                        pass
                    break
        i = text.find("{", (last[1] if last and last[0] == i else i + 1))
    return text[last[0]:last[1]] if last else text


def extract_numbered_list(text: str, where: str = "LLM") -> str:
    """Clean reply -> unchanged. Leaked reply -> the LAST numbered list (a run of lines '1.', '2.', ...)."""
    if not reasoning_leaked(text):
        return text
    _note_leak(where, text)
    text = strip_think_tags(text)
    runs, cur, expect = [], [], 1
    for line in text.splitlines():
        m = re.match(r"^\s*(\d+)[.)]\s+\S", line)
        if m and int(m.group(1)) == expect and not re.match(r"^\s*\d+[.)]\s+\*\*", line):
            cur.append(line)
            expect += 1
        elif m and int(m.group(1)) == 1:
            if cur:
                runs.append(cur)
            cur, expect = [line], 2
        elif not line.strip():
            continue
        else:
            if cur:
                runs.append(cur)
            cur, expect = [], 1
    if cur:
        runs.append(cur)
    return "\n".join(runs[-1]) if runs else ""
