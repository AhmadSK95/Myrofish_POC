"""Async swarm simulator. Spawns N agents per persona, runs two rounds of
voting, returns per-agent takes and an aggregated forecast.

Round 1: each agent reacts independently to ticker + news.
Round 2: each agent sees 3 random neighbors' Round 1 takes (social contagion).

Supports two LLM backends:
  - Anthropic (claude-haiku-4-5)
  - NVIDIA NIM (OpenAI-compatible API, default meta/llama-3.3-70b-instruct)
"""

from __future__ import annotations

import asyncio
import json
import re
import random
from dataclasses import dataclass, asdict
from typing import Literal, Any

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from personas import PERSONAS, Persona
from data import MarketSnapshot


ANTHROPIC_MODEL = "claude-haiku-4-5"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
NVIDIA_DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"

Sentiment = Literal["bullish", "bearish", "neutral"]
Provider = Literal["anthropic", "nvidia"]


@dataclass
class AgentTake:
    agent_id: int
    persona_key: str
    persona_name: str
    round: int
    sentiment: Sentiment
    conviction: int  # 1-10
    horizon: Literal["1d", "1w", "1m"]
    reasoning: str  # short — one sentence


SYSTEM_RULES = """You are simulating a real retail or professional trader reacting to a stock. Stay in character. Be opinionated. Keep your reasoning to ONE short sentence — the way someone would actually voice their take in a chatroom, not a research report.

You MUST respond with valid JSON ONLY, matching this exact schema:
{
  "sentiment": "bullish" | "bearish" | "neutral",
  "conviction": integer 1-10 (1=tepid, 10=high conviction),
  "horizon": "1d" | "1w" | "1m",
  "reasoning": "one short sentence in your character's voice"
}

Output ONLY the JSON object. No prose. No markdown fences. No explanation."""


# Used by Anthropic's structured-output mode
ANTHROPIC_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
        "conviction": {"type": "integer", "minimum": 1, "maximum": 10},
        "horizon": {"type": "string", "enum": ["1d", "1w", "1m"]},
        "reasoning": {"type": "string"},
    },
    "required": ["sentiment", "conviction", "horizon", "reasoning"],
    "additionalProperties": False,
}


def _build_user_round1(market_block: str, persona: Persona) -> str:
    return (
        f"You are {persona.name}.\n{persona.bio}\n\n"
        f"--- MARKET SNAPSHOT ---\n{market_block}\n\n"
        f"What's your take on this stock right now? "
        "Respond as JSON ONLY, matching the schema."
    )


def _build_user_round2(
    market_block: str, persona: Persona, neighbor_takes: list[AgentTake]
) -> str:
    neighbor_lines = []
    for n in neighbor_takes:
        neighbor_lines.append(
            f'  - {n.persona_name} ({n.sentiment}, conv {n.conviction}): "{n.reasoning}"'
        )
    neighbors = "\n".join(neighbor_lines) if neighbor_lines else "  (none)"
    return (
        f"You are {persona.name}.\n{persona.bio}\n\n"
        f"--- MARKET SNAPSHOT ---\n{market_block}\n\n"
        f"--- WHAT OTHERS ARE SAYING ---\n{neighbors}\n\n"
        "You've now heard a few other voices. Re-evaluate. "
        "Stick to your view, update it, or shift conviction — your call. "
        "Stay in character. Respond as JSON ONLY."
    )


def _extract_json(text: str) -> dict:
    """Robust JSON extraction. First try clean parse; if that fails, find the
    first {...} block and parse that. Raises ValueError if nothing parseable."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError(f"No JSON object found in response: {text[:200]}")


def _coerce_take(
    raw: dict, agent_id: int, persona: Persona, round_num: int
) -> AgentTake:
    """Validate and coerce model output into an AgentTake. Defensive — models
    can return slightly off-spec data even with schema instructions."""
    sentiment = str(raw.get("sentiment", "neutral")).lower().strip()
    if sentiment not in ("bullish", "bearish", "neutral"):
        # Fuzzy map common variants
        if sentiment in ("bull", "long", "buy"):
            sentiment = "bullish"
        elif sentiment in ("bear", "short", "sell"):
            sentiment = "bearish"
        else:
            sentiment = "neutral"

    try:
        conviction = int(raw.get("conviction", 5))
    except (TypeError, ValueError):
        conviction = 5
    conviction = max(1, min(10, conviction))

    horizon = str(raw.get("horizon", "1w")).lower().strip()
    if horizon not in ("1d", "1w", "1m"):
        horizon = "1w"

    reasoning = str(raw.get("reasoning", "")).strip() or "(no reasoning provided)"
    if len(reasoning) > 400:
        reasoning = reasoning[:397] + "…"

    return AgentTake(
        agent_id=agent_id,
        persona_key=persona.key,
        persona_name=persona.name,
        round=round_num,
        sentiment=sentiment,  # type: ignore[arg-type]
        conviction=conviction,
        horizon=horizon,  # type: ignore[arg-type]
        reasoning=reasoning,
    )


async def _anthropic_call(
    client: AsyncAnthropic, system: str, user_text: str, max_tokens: int
) -> str:
    """Single call to Anthropic, returns raw text content."""
    resp = await client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        output_config={
            "format": {"type": "json_schema", "schema": ANTHROPIC_OUTPUT_SCHEMA}
        },
        messages=[{"role": "user", "content": user_text}],
    )
    return next((b.text for b in resp.content if b.type == "text"), "")


async def _nvidia_call(
    client: AsyncOpenAI, model: str, system: str, user_text: str, max_tokens: int
) -> str:
    """Single call to NVIDIA NIM via OpenAI-compatible API, returns raw text."""
    resp = await client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.7,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
    )
    return resp.choices[0].message.content or ""


async def _one_call(
    provider: Provider,
    client: Any,
    nvidia_model: str,
    agent_id: int,
    persona: Persona,
    user_text: str,
    round_num: int,
) -> AgentTake:
    """Dispatch to the right provider, parse + coerce result, fail-safe to neutral."""
    try:
        if provider == "anthropic":
            text = await _anthropic_call(client, SYSTEM_RULES, user_text, 400)
        else:
            text = await _nvidia_call(client, nvidia_model, SYSTEM_RULES, user_text, 400)
        raw = _extract_json(text)
        return _coerce_take(raw, agent_id, persona, round_num)
    except Exception as e:
        return AgentTake(
            agent_id=agent_id,
            persona_key=persona.key,
            persona_name=persona.name,
            round=round_num,
            sentiment="neutral",
            conviction=1,
            horizon="1d",
            reasoning=f"[error: {type(e).__name__}]",
        )


async def run_swarm(
    snapshot: MarketSnapshot,
    provider: Provider,
    api_key: str,
    agents_per_persona: int = 5,
    nvidia_model: str = NVIDIA_DEFAULT_MODEL,
    progress_cb=None,
) -> dict:
    """Run the two-round swarm. Returns dict with round1, round2, summaries."""
    if provider == "anthropic":
        client: Any = AsyncAnthropic(api_key=api_key)
    elif provider == "nvidia":
        client = AsyncOpenAI(api_key=api_key, base_url=NVIDIA_BASE_URL)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    market_block = snapshot.as_prompt_block()

    roster: list[tuple[int, Persona]] = []
    aid = 0
    for p in PERSONAS:
        for _ in range(agents_per_persona):
            roster.append((aid, p))
            aid += 1
    total = len(roster)

    try:
        # --- Round 1 ---
        if progress_cb:
            progress_cb(f"Round 1: {total} agents reacting independently…", 0.05)

        round1: list[AgentTake] = await asyncio.gather(
            *[
                _one_call(
                    provider, client, nvidia_model, aid, p,
                    _build_user_round1(market_block, p), 1,
                )
                for aid, p in roster
            ]
        )

        if progress_cb:
            progress_cb("Round 1 complete. Mixing the tank…", 0.5)

        # --- Round 2 (with neighbor takes) ---
        rng = random.Random(42)
        round2_tasks = []
        for aid, p in roster:
            pool = [t for t in round1 if t.agent_id != aid]
            neighbors = rng.sample(pool, k=min(3, len(pool)))
            round2_tasks.append(
                _one_call(
                    provider, client, nvidia_model, aid, p,
                    _build_user_round2(market_block, p, neighbors), 2,
                )
            )

        if progress_cb:
            progress_cb(f"Round 2: {total} agents updating after social signal…", 0.55)

        round2: list[AgentTake] = await asyncio.gather(*round2_tasks)

        if progress_cb:
            progress_cb("Aggregating swarm consensus…", 0.95)

        return {
            "round1": [asdict(t) for t in round1],
            "round2": [asdict(t) for t in round2],
            "summary": _summarize(round2),
            "round1_summary": _summarize(round1),
            "total_agents": total,
            "provider": provider,
            "model": ANTHROPIC_MODEL if provider == "anthropic" else nvidia_model,
        }
    finally:
        # Cleanup underlying httpx clients
        try:
            await client.close()
        except Exception:
            pass


def _summarize(takes: list[AgentTake]) -> dict:
    if not takes:
        return {
            "bullish": 0, "bearish": 0, "neutral": 0,
            "bullish_pct": 0.0, "bearish_pct": 0.0, "neutral_pct": 0.0,
            "weighted_score": 0.0, "n": 0,
        }
    counts = {"bullish": 0, "bearish": 0, "neutral": 0}
    weighted = 0.0
    total_w = 0
    for t in takes:
        counts[t.sentiment] += 1
        sign = {"bullish": 1, "bearish": -1, "neutral": 0}[t.sentiment]
        weighted += sign * t.conviction
        total_w += t.conviction
    n = len(takes)
    return {
        "bullish_pct": counts["bullish"] / n * 100,
        "bearish_pct": counts["bearish"] / n * 100,
        "neutral_pct": counts["neutral"] / n * 100,
        "bullish": counts["bullish"],
        "bearish": counts["bearish"],
        "neutral": counts["neutral"],
        "weighted_score": weighted / total_w if total_w else 0.0,
        "n": n,
    }
