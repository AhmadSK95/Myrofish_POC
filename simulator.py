"""Async swarm simulator. Spawns N agents per persona, runs two rounds of
voting, returns per-agent takes and an aggregated forecast.

Round 1: each agent reacts independently to ticker + news.
Round 2: each agent sees 3 random neighbors' Round 1 takes (social contagion).
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass, asdict
from typing import Literal

from anthropic import AsyncAnthropic

from personas import PERSONAS, Persona
from data import MarketSnapshot


MODEL = "claude-haiku-4-5"
Sentiment = Literal["bullish", "bearish", "neutral"]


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

You must respond with valid JSON matching this schema:
{
  "sentiment": "bullish" | "bearish" | "neutral",
  "conviction": integer 1-10 (1=tepid, 10=high conviction),
  "horizon": "1d" | "1w" | "1m",
  "reasoning": "one short sentence in your character's voice"
}

Output ONLY the JSON. No prose, no markdown."""


OUTPUT_SCHEMA = {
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
        f"What's your take on {persona.name.split()[0]}'s position? "
        "Respond as JSON."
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
        "You've now heard a few other voices. Re-evaluate your position. "
        "You can stick to your view, update it, or shift conviction. "
        "Stay in character. Respond as JSON."
    )


async def _one_call(
    client: AsyncAnthropic,
    agent_id: int,
    persona: Persona,
    user_text: str,
    round_num: int,
) -> AgentTake:
    try:
        resp = await client.messages.create(
            model=MODEL,
            max_tokens=400,
            system=SYSTEM_RULES,
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": OUTPUT_SCHEMA,
                }
            },
            messages=[{"role": "user", "content": user_text}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), "")
        data = json.loads(text)
        return AgentTake(
            agent_id=agent_id,
            persona_key=persona.key,
            persona_name=persona.name,
            round=round_num,
            sentiment=data["sentiment"],
            conviction=int(data["conviction"]),
            horizon=data["horizon"],
            reasoning=data["reasoning"].strip(),
        )
    except Exception as e:
        # Fail-safe: neutral, low-conviction take, surface the error in reasoning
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
    agents_per_persona: int = 5,
    api_key: str | None = None,
    progress_cb=None,
) -> dict:
    """Run the two-round swarm. Returns dict with round1, round2, summary."""
    client = AsyncAnthropic(api_key=api_key)
    market_block = snapshot.as_prompt_block()

    # Build agent roster: agents_per_persona of each persona
    roster: list[tuple[int, Persona]] = []
    aid = 0
    for p in PERSONAS:
        for _ in range(agents_per_persona):
            roster.append((aid, p))
            aid += 1

    total = len(roster)

    # --- Round 1: independent reactions ---
    if progress_cb:
        progress_cb(f"Round 1: {total} agents reacting independently…", 0.05)

    round1_tasks = [
        _one_call(client, aid, p, _build_user_round1(market_block, p), 1)
        for aid, p in roster
    ]
    round1: list[AgentTake] = await asyncio.gather(*round1_tasks)

    if progress_cb:
        progress_cb("Round 1 complete. Mixing the tank…", 0.5)

    # --- Round 2: each agent sees 3 random neighbors ---
    rng = random.Random(42)
    round2_tasks = []
    for aid, p in roster:
        neighbor_pool = [t for t in round1 if t.agent_id != aid]
        neighbors = rng.sample(neighbor_pool, k=min(3, len(neighbor_pool)))
        round2_tasks.append(
            _one_call(client, aid, p, _build_user_round2(market_block, p, neighbors), 2)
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
    }


def _summarize(takes: list[AgentTake]) -> dict:
    if not takes:
        return {"bullish": 0, "bearish": 0, "neutral": 0, "weighted_score": 0.0}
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
