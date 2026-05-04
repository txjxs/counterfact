"""
llm_roadmap.py — LLM-powered natural language roadmap generation.

Uses NVIDIA NIM (OpenAI-compatible) to turn raw counterfactual diffs
into a clear, empathetic, actionable narrative for rejected applicants.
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
    Generate a human-friendly roadmap narrative from structured recourse data.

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
            f"  (difficulty weight: {a.get('cost_weight', '?')})"
        )

    consq_lines = []
    for c in consequences:
        consq_lines.append(
            f"  - {c['label']}: {c['orig_fmt']} -> {c['cf_fmt']} (changes automatically)"
        )

    level_desc = {
        1: "strict constraints (high confidence, most realistic)",
        2: "relaxed constraints (moderate confidence)",
        3: "nearest approved neighbor profile (aspirational long-term goal)",
    }.get(level, "unknown")

    context = f"""APPLICANT RECOURSE DATA:

Required actions (things the applicant must do):
{chr(10).join(action_lines) if action_lines else "  None"}

Automatic consequences (change on their own):
{chr(10).join(consq_lines) if consq_lines else "  None"}

Plan confidence: {confidence:.0%}
Overall difficulty score: {difficulty:.1f}/200
Method: Level {level} — {level_desc}
Valid plan: {"Yes — flips model prediction to Approved" if is_valid else "Partial — some constraints not fully met"}
"""

    prompt = f"""You are a friendly financial advisor helping a rejected loan applicant understand what they can do to get approved next time.

Given the recourse data below, write a clear, encouraging roadmap. Rules:
- Address the applicant directly ("you")
- Explain each action in plain English — what to do and briefly why it helps
- Mention the automatic consequences naturally (e.g., "this will also lower your monthly payment")
- Keep it concise — 4-8 sentences total
- Be honest about difficulty but encouraging
- End with one motivating sentence
- Do NOT use bullet points or numbered lists — write flowing prose paragraphs
- Do NOT repeat raw numbers excessively — round and use natural language ("about $11,000" not "$11,075.00")

{context}"""

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a concise, empathetic financial advisor. Write in a warm but professional tone. Keep responses under 150 words."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Could not generate AI roadmap: {e}"
