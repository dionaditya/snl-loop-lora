"""Dataset registry + schema-tolerant converters for the SenseNova-Loop-9B long-context LoRA run.

Same sources as the LFM3 Plateau run (datasets_lfm3.py), plus the missing
creative/long-form sources that the earlier run had to skip.  Converters return
either a chat message list or a raw string, exactly like the LFM3 version, so
that the two runs stay comparable.

Differences from the LFM3 version (deliberate):
  * rows are NOT capped at 800 by default -- ``limit`` is advisory and
    ``prepare_data.py --rows-scale`` controls how many rows each source may
    contribute;
  * ``angrygiraffe/`` (invalid repo id) and the script-based
    ``bigcode/commitpackft`` are dropped; commitpackft is loaded from raw JSONL
    in the LFM2.5 pipeline instead;
  * long-form creative sources are kept: LongWriter-6k, writingprompts,
    combined-roleplay, 3dcodeverse.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from datasets import load_dataset

# key, repo, optional config/split, and the row cap the LFM3 run used.
# ``limit`` here is only a *default* cap; the builder overrides it.
DATASETS: List[Dict[str, Any]] = [
    dict(key="smartcode_fable", repo="mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x", limit=1118),
    dict(key="react_code", repo="cfahlgren1/react-code-instructions", limit=74428),
    dict(key="html_css_js_cot", repo="AdhyanshVerma/html-css-js-cot", limit=2645),
    dict(key="cot_code_instruction", repo="DONG19/CoT_code_instruction_dataset", limit=20022),
    dict(key="cot_math", repo="Open-COT-Data/COT-Dataset-Math", limit=7500),
    dict(key="cot_physics", repo="0xZee/dataset-CoT-Physics-2254", limit=2254),
    dict(key="agentic_trajectories", repo="thoughtworks/agentic-coding-trajectories", limit=15000),
    dict(key="codeforces_cots", repo="open-r1/codeforces-cots", config="solutions_py_decontaminated", limit=253876),
    dict(key="qwen35_toolcalling", repo="Mustafaege/qwen3.5-toolcalling-v1", limit=51004),
    dict(key="vulcan", repo="xlelords/vulcan", limit=5000),
    dict(key="supra_cot", repo="SupraLabs/Supra-Reasoning-CoT-Dataset-v2", limit=2785),
    dict(key="3dcodeverse", repo="3dcodeverse/3dcodeverse-2m", config="default", split="text",
         limit=2043227, reservoir=True),
    dict(key="maple", repo="tudor-iustin22/maple", limit=16000),
    dict(key="webdev", repo="ameeq-ul-haq/WebDev-Dataset", limit=100),
    dict(key="nextjs", repo="Tesslate/Next.js-Dataset", limit=49954),
    dict(key="hermes_nocot", repo="LiteMind/hermes-agent-NoCOT", limit=7055, reservoir=True),
    dict(key="longwriter", repo="zai-org/LongWriter-6k", limit=6000),
    dict(key="writingprompts", repo="euclaise/writingprompts", limit=200000),
    dict(key="combined_roleplay", repo="agentlans/combined-roleplay",
         data_files="multiturn_mix_v3_k1000.jsonl.zst", limit=16000),
    dict(key="claude_reasoning", repo="angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k", limit=8700),
]


def _first(row: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        if k in row:
            v = row[k]
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            if isinstance(v, (list, dict)) and len(v) == 0:
                continue
            return v
    return None


def _norm_messages(msgs: Any) -> Optional[List[Dict[str, str]]]:
    out: List[Dict[str, str]] = []
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list):
        return None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or "user"
        content = m.get("content")
        if content is None:
            content = m.get("value") or m.get("text") or ""
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    parts.append(str(c.get("text") or c.get("content") or ""))
                else:
                    parts.append(str(c))
            content = "".join(parts)
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        role = {"human": "user", "gpt": "assistant", "model": "assistant",
                "assistant": "assistant", "system": "system", "user": "user",
                "tool": "tool"}.get(role, role)
        if content.strip():
            out.append({"role": role, "content": content})
    return out or None


def _qa(question: Any, answer: Any) -> Optional[List[Dict[str, str]]]:
    if question and answer:
        return [
            {"role": "user", "content": str(question)},
            {"role": "assistant", "content": str(answer)},
        ]
    return None


def _think(cot: Any, answer: Any) -> str:
    """Fold a separate CoT field into a Qwen-style think block.

    The SenseNova chat template splits assistant content on ``</think>`` and
    re-renders the reasoning part inside `` thinking``.  Keeping the CoT as a
    real think block (instead of prepending it to the answer) teaches the model
    to *end* its deliberation, which is what the memory-following behaviour
    depends on.
    """
    cot = str(cot).strip()
    ans = str(answer).strip()
    if cot.startswith(" thinking"):
        cot = cot[len(" thinking"):].lstrip("\n")
    if ans.startswith(" thinking"):
        return ans
    return f" thinking\n{cot}\n</think>\n\n{ans}"


def convert_row(key: str, row: Dict[str, Any]) -> Optional[Any]:
    # 1) message-style datasets
    msgs = _first(row, ["messages", "messages_json", "conversations", "conversation",
                        "chat", "trajectory"])
    if msgs is not None:
        nm = _norm_messages(msgs)
        if nm:
            return nm

    # 2) key-specific layouts
    if key == "html_css_js_cot":
        q = _first(row, ["question_text"])
        cot = _first(row, ["question_thinking_trace"])
        a = _first(row, ["question_full_response"])
        if not a:
            return None
        if cot and "</think>" not in str(a):
            a = _think(cot, a)
        return _qa(q, a)
    if key in ("cot_code_instruction", "cot_math"):
        ins = _first(row, ["instruction", "question", "problem"])
        inp = _first(row, ["input", "context"])
        out = _first(row, ["output", "response", "answer", "solution"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, out)
    if key == "cot_physics":
        q = _first(row, ["question", "problem"])
        a = _first(row, ["response", "answer", "solution"])
        cot = _first(row, ["CoT", "cot"])
        if cot and a:
            a = _think(cot, a)
        return _qa(q, a)
    if key == "codeforces_cots":
        q = _first(row, ["prompt", "problem", "query", "question", "title"])
        a = _first(row, ["generation", "solution", "response", "answer", "output"])
        return _qa(q, a)
    if key == "3dcodeverse":
        txt = _first(row, ["text", "content", "prompt", "code"])
        return str(txt) if txt else None
    if key == "webdev":
        ins = _first(row, ["instruction", "prompt", "question", "task"])
        inp = _first(row, ["input", "context"])
        q = f"{ins}\n\n{inp}" if inp else ins
        return _qa(q, _first(row, ["output", "response", "answer", "completion"]))
    if key == "nextjs":
        q = _first(row, ["question", "instruction", "prompt", "task"])
        a = _first(row, ["response", "output", "answer", "completion"])
        reasoning = _first(row, ["reasoning", "CoT"])
        if reasoning and a and "</think>" not in str(a):
            a = _think(reasoning, a)
        return _qa(q, a)
    if key == "maple":
        return _qa(_first(row, ["input", "instruction", "question", "prompt", "problem"]),
                   _first(row, ["output", "response", "answer", "solution", "completion"]))
    if key == "supra_cot":
        q = _first(row, ["user", "instruction", "question", "prompt", "problem"])
        cot = _first(row, ["CoT", "cot", "thinking"])
        a = _first(row, ["assistant", "output", "response", "answer", "solution"])
        if cot and a and "</think>" not in str(a):
            a = _think(cot, a)
        return _qa(q, a)
    if key == "vulcan":
        return _qa(_first(row, ["instruction", "question", "prompt"]),
                   _first(row, ["output", "response", "answer", "completion"]))
    if key == "agentic_trajectories":
        return _qa(_first(row, ["instruction", "question", "prompt", "task"]),
                   _first(row, ["output", "response", "answer", "trajectory"]))
    if key == "writingprompts":
        return _qa(_first(row, ["prompt", "question"]), _first(row, ["story", "response", "output"]))

    # 3) generic fallbacks for any dataset
    q = _first(row, ["instruction", "question", "prompt", "problem", "input", "query", "text"])
    a = _first(row, ["output", "response", "answer", "solution", "completion", "messages"])
    if q is not None and a is not None and isinstance(q, str) and isinstance(a, str):
        return _qa(q, a)
    txt = _first(row, ["text", "content", "code"])
    if isinstance(txt, str) and txt.strip():
        return txt
    return None


def entry_dataset(entry: Dict[str, Any], streaming: bool = True):
    kw: Dict[str, Any] = {}
    if entry.get("config"):
        kw["name"] = entry["config"]
    if entry.get("data_files"):
        kw["data_files"] = entry["data_files"]
    return load_dataset(entry["repo"], split=entry.get("split", "train"),
                        streaming=streaming, **kw)


def iter_rows(entry: Dict[str, Any], max_rows: int, seed: int = 0,
              streaming: bool = True):
    """Yield converted samples for one source, stopping at ``max_rows``.

    Rows that fail conversion are skipped without consuming the row budget, so
    a source with a few malformed rows still delivers ``max_rows`` examples.
    """
    ds = entry_dataset(entry, streaming=streaming)
    if streaming and entry.get("reservoir"):
        try:
            ds = ds.shuffle(seed=seed, buffer_size=2000)
        except Exception:
            pass
    got = 0
    for row in ds:
        out = convert_row(entry["key"], row)
        if out is None:
            continue
        yield out
        got += 1
        if got >= max_rows:
            break
