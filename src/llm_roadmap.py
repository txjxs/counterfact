"""
llm_roadmap.py — LLM-powered natural language roadmap generation.

Uses NVIDIA NIM (OpenAI-compatible) to turn raw counterfactual diffs
into a clear, concise, actionable summary for rejected applicants.
"""

import os
from typing import Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    """Lazy-init the NIM client."""
    global _client
    if _client is None:
        api_key = os.getenv("NVIDIA_NIM_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_NIM_API_KEY not set in .env")
        _client = OpenAI(
            api_key=api_key,
            base_url="https://integrate.api.nvidia.com/v1",
        )
    return _client


def generate_llm_roadmap(
    actions: List[Dict],
    consequences: List[Dict],
    confidence: float,
    difficulty: float,
    level: int,
    is_valid: bool,
    model: str = "meta/llama-3.1-70b-instruct",
) -> str:
    """
    Generate a concise, plain-English roadmap from structured recourse data.

    Parameters
    ----------
    actions : list of dict
        Each dict has: label, direction, orig_fmt, cf_fmt, pct, cost_weight
    consequences : list of dict
        Same format, but these are auto-derived changes.
    confidence : float (0-1)
    difficulty : float
    level : int (1-4)
    is_valid : bool

    Returns
    -------
    str : Natural language roadmap.
    """
    # Build the structured context for the LLM
    action_lines = []
    for i, a in enumerate(actions, 1):
        pct_str = f" ({a['pct']:+.0f}%)" if a.get('pct') is not None else ""
        action_lines.append(
            f"  {i}. {a['direction']} {a['label']}: {a['orig_fmt']} -> {a['cf_fmt']}{pct_str}"
        )

    consq_lines = []
    for c in consequences:
        consq_lines.append(
            f"  - {c['label']}: {c['orig_fmt']} -> {c['cf_fmt']} (derived automatically)"
        )

    context = f"""RECOURSE PLAN:

Actions the applicant must take:
{chr(10).join(action_lines) if action_lines else "  None"}

Side effects (these change automatically as a result of the actions above):
{chr(10).join(consq_lines) if consq_lines else "  None"}

Plan confidence: {confidence:.0%}
Difficulty: {difficulty:.1f}/200
"""

    prompt = f"""Rewrite the recourse plan below as a short, clear summary for a loan applicant.

STRICT RULES:
- Maximum 4-5 sentences. Be direct.
- State each required action plainly: what to change, from what, to what.
- Mention side effects briefly in one sentence (e.g., "As a result, your monthly installment will drop to $279").
- Do NOT invent causal relationships between actions. Each action is independent unless listed as a side effect.
- Do NOT be a therapist. No "I understand this is hard" or "I'm here to help." Just state the plan.
- Do NOT use bullet points or numbered lists.
- Round numbers naturally (say "about $11,000" not "$11,075").
- End with one short sentence about the overall difficulty level.

{context}"""

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a direct, no-nonsense financial advisor. "
                        "Write concise plain English. No fluff, no filler, no therapy. "
                        "Never invent explanations for why one change helps another "
                        "unless explicitly told they are connected. "
                        "Max 80 words."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=200,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Could not generate AI roadmap: {e}"
