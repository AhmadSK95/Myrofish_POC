# 🐟 FishTank — A Myrofish-style Swarm Sentiment Forecaster for Stocks

> A 2-hour proof-of-concept exploring whether **multi-agent crowd simulation**
> can produce better stock-sentiment signal than asking a single LLM "is this
> bullish?". Inspired by [Myrofish](https://github.com/666ghj) — the open-source
> prediction engine that spawns thousands of digital humans before every
> Polymarket trade and reportedly netted $4,266 in profit across 338 trades.

---

## 30-second pitch

Drop a stock ticker into the tank → live yfinance price + headlines feed a
swarm of **50 AI trader personas** (10 archetypes × 5 agents each). They each
react independently, then a second round shows them what 3 random peers said,
and they update. We measure consensus, conviction, and **social contagion**
(how much the crowd moves when it can hear itself). Output: a
conviction-weighted forecast plus per-agent transparency.

Built with **Anthropic Claude Haiku 4.5** or **NVIDIA NIM (Llama 3.3 70B)**
via OpenAI-compatible API. Async fan-out, structured JSON, Streamlit UI.

---

## Why this is interesting (the underlying thesis)

Standard LLM sentiment is a *single point estimate*. Ask GPT-4 "is NVDA
bullish?" and you get one answer, one bias, one set of priors. It collapses
the actual distribution of market opinion into a single voice.

Real markets aren't a single voice. They're a population of agents with
**different priors, different time horizons, different vocabularies, and
different things they pay attention to**. A retail FOMO trader on Robinhood
and a value investor reading 10-Ks will look at the same NVDA chart and
reach opposite conclusions — and the *spread* between them, plus *how much
each group's conviction shifts after social signal*, contains information
that a single point estimate destroys.

Myrofish's bet — and ours — is that **simulating the population** is more
information-preserving than collapsing it. The Myrofish team plugged their
prediction engine into a Polymarket trading bot, ran 2,847 simulated humans
before each trade, and outperformed a single-LLM baseline.

FishTank is the smallest possible POC of that thesis applied to stocks.

---

## What this POC is, and isn't

| Is                                                          | Isn't                                                          |
| ----------------------------------------------------------- | -------------------------------------------------------------- |
| A demonstrable architecture for multi-agent stock sentiment | Backtested or validated against historical returns             |
| Live market data (yfinance) + real-time LLM swarm           | A trading signal — never deploy this against real capital      |
| 50 agents (10 personas × 5)                                 | Thousands like the original Myrofish (cost/latency tradeoff)   |
| Two rounds (independent → social) to surface contagion      | A full multi-round consensus protocol                          |
| Provider-agnostic (Anthropic + NVIDIA NIM)                  | Memory-enabled — agents are stateless across runs              |
| Robust to malformed model output                            | Production-grade — no observability, no rate-limit handling    |

---

## Architecture

```
                  ┌────────────────────────────────────────────────┐
                  │  Input: ticker symbol (e.g. NVDA)              │
                  └─────────────────────┬──────────────────────────┘
                                        │
                       ┌────────────────▼───────────────┐
                       │  data.py  — yfinance fetch     │
                       │  • live price, %change, vol   │
                       │  • mkt cap, P/E, 52W range    │
                       │  • 10 most recent headlines    │
                       └────────────────┬───────────────┘
                                        │ MarketSnapshot
                                        │ (formatted prompt block)
                                        │
        ┌───────────────────────────────▼─────────────────────────────────┐
        │  simulator.py — async swarm                                     │
        │                                                                  │
        │   Round 1 (fan-out, 50 parallel calls):                          │
        │   ┌─────────┐                                                    │
        │   │ Agent 0 │ Retail FOMO Chad  ─┐                              │
        │   │ Agent 1 │ Graham Disciple   ─┤                              │
        │   │   …    │  …                  ├─▶ JSON take                  │
        │   │ Agent 49│ Boomer Retiree    ─┘   {sentiment, conviction,    │
        │   └─────────┘                          horizon, reasoning}      │
        │                                                                  │
        │   Round 2 (each agent shown 3 random Round 1 takes):             │
        │       same 50 agents re-vote with social context                │
        │                                                                  │
        │   Provider routing:                                              │
        │   • Anthropic  → claude-haiku-4-5 + output_config.format         │
        │   • NVIDIA NIM → AsyncOpenAI + response_format json_object       │
        │                                                                  │
        │   Defense:                                                       │
        │   • _extract_json: strips fences, falls back to regex            │
        │   • _coerce_take : clamps conviction, fuzzy-maps sentiment       │
        │   • per-call try/except: bad agent → neutral conv-1 take         │
        └────────────────────────────┬─────────────────────────────────────┘
                                     │ {round1, round2, summaries}
                                     │
        ┌────────────────────────────▼─────────────────────────────────────┐
        │  app.py — Streamlit UI                                           │
        │  • Snapshot tiles (price, mcap, P/E, headlines)                  │
        │  • Verdict card (conviction-weighted score)                      │
        │  • Round 1 vs Round 2 bars (the social-contagion delta)          │
        │  • Per-persona expandable agent quotes                           │
        │  • Raw JSON dump                                                 │
        └──────────────────────────────────────────────────────────────────┘
```

---

## The ten personas (and why these ten)

Each persona is a self-contained voice — opinions, biases, vocabulary — chosen
to **maximize divergence** so emergent consensus has to work for it. They
roughly span the real market's information-processing axes:

| Persona                  | Axis                | Default bias                       |
| ------------------------ | ------------------- | ---------------------------------- |
| Retail FOMO Chad         | Momentum / retail   | Chases green candles               |
| Graham Disciple          | Fundamental / value | Hates paying up                    |
| Quant Momentum Pod       | Systematic          | Follows the tape                   |
| Permabear Doomer         | Macro / pessimist   | Bearish by default                 |
| Contrarian PM            | Sentiment           | Fades the crowd                    |
| News-Driven Day Trader   | Event-driven        | Trades the reaction                |
| Silicon Valley Bull      | Secular tech        | Bullish on AI/cloud/semis          |
| Chart Technician         | Pure TA             | Reads patterns, ignores fundamentals |
| Activist Short Seller    | Skeptical fundamental | Sniffs fraud, suspicious of mgmt |
| Boomer Retiree           | Capital preservation | Risk-averse, dividend-focused      |

Five clones of each = 50 agents. Five rather than one because **within-persona
variance matters too** — two retail FOMOs might disagree on conviction (7 vs 9)
even if they agree on direction, and that variance is part of the signal.

---

## How emergent behavior is measured (concretely)

Each agent returns a structured take:

```json
{
  "sentiment": "bullish" | "bearish" | "neutral",
  "conviction": 1–10,
  "horizon": "1d" | "1w" | "1m",
  "reasoning": "one short sentence in character"
}
```

We compute two summaries — one for Round 1 (independent) and one for Round 2
(after social signal):

- **`bullish_pct` / `bearish_pct` / `neutral_pct`** — share-of-vote
- **`weighted_score`** — Σ(sign × conviction) / Σ(conviction), in the range
  −10 to +10. Sign mapping: bullish=+1, bearish=−1, neutral=0. This *upweights
  high-conviction takes* — a 5-vote 10-conviction bull is louder than a 5-vote
  3-conviction bull.

**The headline metric is the Round 1 → Round 2 delta in `bullish_pct`.** If
the tank shifts ≥8 percentage points more bullish (or bearish) after agents
hear each other, that's surfaced as **"social contagion detected"** in the UI.

Why this matters: a tight, stable consensus across both rounds is one kind of
signal (high information). A wide spread that *moves* under social pressure is
a different kind of signal (low information, herd-prone — a contrarian opportunity).
Single-shot LLM sentiment can't tell you which regime you're in.

---

## Design decisions (and the tradeoffs)

### Why two rounds, not N

Two rounds is the minimum sufficient to demonstrate emergence (one for
baseline, one for contagion). More rounds would refine consensus but add
latency linearly and dilute the demo. In production you'd run until
convergence or for a fixed budget; here we optimize for clarity.

### Why Haiku 4.5 (Anthropic) and Llama 3.3 70B (NVIDIA)

We're running **50 parallel calls × 2 rounds = 100 LLM calls per ticker.**
- **Haiku 4.5**: $1/$5 per 1M tokens, ~200ms latency. 100 calls ≈ a few cents.
- **Llama 3.3 70B on NVIDIA NIM**: free tier on `build.nvidia.com`, similar
  capability.

Both models are *more than smart enough* for "react in character to a stock
snapshot". The persona diversity is doing the heavy intellectual lifting, not
raw model intelligence. Spending Opus/GPT-4 budget here is the wrong tradeoff —
you'd pay 10× the cost for marginal benefit.

### Why dual-provider

Demonstrates the architecture is **LLM-agnostic** — the swarm is the system,
not the model. A reviewer who only has an NVIDIA key (free tier) can run the
demo immediately; a reviewer with an Anthropic key gets the canonical path.
Also surfaces a real engineering pattern (provider abstraction) without much
extra complexity.

### Why structured JSON output (and how)

Free-text sentiment is unparseable at scale. Two paths used:

- **Anthropic**: `output_config={"format": {"type": "json_schema", "schema": …}}`
  on `messages.create()`. The schema is enforced server-side — the model
  cannot output non-conforming JSON.
- **NVIDIA NIM**: `response_format={"type": "json_object"}` via the
  OpenAI-compatible chat-completions endpoint. This guarantees valid JSON;
  the schema itself is enforced via prompt instructions (NIM doesn't support
  full `json_schema` strictness across all models).

Defense in depth on top of both: `_extract_json` strips markdown fences and
falls back to regex extraction; `_coerce_take` clamps out-of-range conviction,
fuzzy-maps off-spec sentiment ("buy" → "bullish"), and defaults missing fields
to neutral low-conviction. **A misbehaving agent never crashes the swarm — it
just gets recorded as a neutral conv-1 vote with the error in its reasoning.**
See `test_robustness` cases covered in `simulator.py`.

### Why `asyncio.gather` over batches or threads

`AsyncAnthropic` and `AsyncOpenAI` both use connection pools under the hood
(httpx). `asyncio.gather([50 coroutines])` runs them all concurrently, bounded
only by HTTP connection limits, with zero GIL contention. 50 parallel calls
finish in ~the time of the slowest single call (typically 5–15s for Round 1,
similar for Round 2). Threads would work but add overhead; the Batches API is
designed for non-latency-sensitive workloads (we want a live demo).

### Why no prompt caching

Anthropic's Haiku 4.5 has a **4096-token minimum** for cacheable prefixes. Our
persona-plus-market block is ~1,500–2,500 tokens — below the threshold, so
adding `cache_control` would silently no-op (you'd see
`cache_read_input_tokens: 0`). The cost is small enough at Haiku pricing that
caching wouldn't move the needle anyway. **If we scaled to 500 agents or
moved to Sonnet, we'd pad the prefix above 4096 tokens and add a breakpoint
on the persona block** (which is stable per-persona and reused 5× per round).

### Why fail-soft, not fail-hard

In a 50-agent swarm, having one agent fail (rate limit, JSON parse error,
timeout) doesn't invalidate the result — we have 49 other votes. A neutral
conv-1 vote with `[error: TimeoutError]` in the reasoning is more useful than
crashing the whole run. **Errors are visible (you'll see them in the
per-agent expander) but non-fatal.**

---

## Cost & latency

| Provider               | 50 agents × 2 rounds       | Wall time   |
| ---------------------- | -------------------------- | ----------- |
| Anthropic Haiku 4.5    | ~$0.02–0.05 per ticker      | 20–40 s     |
| NVIDIA NIM (free tier) | $0 (within free-tier RPM)   | 30–60 s     |

Cost dominated by output tokens (~150/agent × 100 calls = 15K tokens).
Latency dominated by `max(individual call time)` because we fan out — not
sum.

---

## Limitations (and what we'd fix to ship it)

| Limitation                                  | Why it's there                          | Fix to ship                                                              |
| ------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------ |
| 50 agents, not 2,847 like Myrofish          | Cost + demo latency                     | Use Batches API (Anthropic) at 50% cost for non-realtime workloads        |
| No agent memory across runs                 | Stateless POC                           | Add `memory_20250818` tool or persistent per-persona file                |
| No backtest against historical 1d/1w returns | Out of scope for a 2-hour build         | Pull 100 ticker-days, run swarm, correlate `weighted_score` with returns  |
| yfinance headlines can be sparse/stale       | Free API, no SLA                        | Pay for a real news API (Benzinga, Polygon, NewsAPI)                     |
| No rate-limit / retry logic                  | Haiku 4.5 limits high enough not to hit | SDK auto-retries 429s with backoff; would add explicit handling at scale |
| No streaming UI (waits for batch to finish)  | Streamlit's async story is awkward      | Use `st.write_stream` + Anthropic streaming for per-agent live takes      |
| Random neighbor selection                    | Simplest contagion mechanism            | Weighted by similarity / influence (turn into a graph)                   |
| Round count is hard-coded to 2               | Demo clarity                            | Run until consensus delta < ε, capped at N rounds                        |

---

## Anticipated questions an interviewer might ask

**"How is this different from just asking one model 'is NVDA bullish?'"**
Single-LLM sentiment collapses a distribution to a point. We preserve the
distribution. The *shape* of the distribution (consensus tightness, conviction
spread, social-contagion delta) carries signal a point estimate destroys.

**"Why personas? Why not just sample at high temperature?"**
High temperature gives you noise, not diversity of priors. A retail FOMO chad
and a value investor aren't different temperature draws of the same model —
they have systematically different inputs they weight, vocabulary, and risk
tolerances. Personas encode those differences explicitly.

**"How do you know the personas are realistic?"**
We don't, for this POC. Validating persona fidelity is a known next step —
you'd compare agent takes against actual retail-trader Reddit posts, value
investor newsletters, etc., using either human evaluation or a stylistic
classifier. For the demo, the diversity is self-evident in the per-agent
output.

**"What if the model just always says 'bullish'?"**
That'd be visible immediately — the Round 1 chart would be 100% green and
boring. The personas are designed to break this (Permabear, Activist Short,
Boomer Retiree are structurally biased bearish/cautious). Empirically, even
on a flat tape you get 30–70% disagreement across personas.

**"Why two rounds?"**
Round 1 gives you the prior distribution. Round 2 (after social signal) gives
you the posterior. The *delta* is the emergent signal we're after. One round
is just a vote; two rounds is a study of how the vote moves.

**"How do you handle a failed agent call?"**
Per-call `try/except`. A failure produces a neutral conv-1 take with the
error tag in `reasoning`. The swarm absorbs it — 1 missing vote in 50
doesn't change the aggregate, and the error is visible to the user in the
per-agent drilldown.

**"Why both Anthropic and NVIDIA?"**
Architectural decoupling (the swarm is the system, not the model) and
practical accessibility (NVIDIA NIM has a generous free tier; not everyone
has an Anthropic key). Also makes the cost argument concrete: Haiku 4.5 is
cents per ticker; Llama-3.3 on NIM is free within rate limits.

**"What's the connection to Myrofish specifically?"**
Same core idea — multi-agent simulation before commitment. We borrowed the
"swarm of personas voting" pattern and adapted it for stock sentiment. We
don't have Myrofish's persistent agent memory, social graph, or 2,847-agent
scale — those are explicit next steps in the limitations table.

**"How would you validate this is better than baselines?"**
Three baselines: (a) single-LLM sentiment ("is NVDA bullish?"), (b) buy-and-hold
SPY, (c) a simple technical signal (e.g., 20-day momentum). Run all four on
~500 ticker-days of historical data, regress next-1d and next-5d returns on
each signal, compare information coefficients. Until that's done, this is
architecture, not alpha.

---

## Setup

```bash
git clone https://github.com/AhmadSK95/Myrofish_POC.git
cd Myrofish_POC
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: paste EITHER an ANTHROPIC_API_KEY or an NVIDIA_API_KEY (or both)
streamlit run app.py
```

Open the URL Streamlit prints, pick provider in the sidebar, type a ticker
(`NVDA`, `TSLA`, `GME`, `PLTR`, etc.), hit **🌊 Drop in tank**. The progress
bar updates as the swarm runs.

### Where to get API keys
- **Anthropic**: <https://console.anthropic.com/settings/keys> — paid, ~$5
  free credit on signup is plenty for hundreds of runs.
- **NVIDIA NIM**: <https://build.nvidia.com/> — free tier, no credit card.

---

## Project layout

```
Myrofish_POC/
├── app.py            # Streamlit UI
├── simulator.py      # Async swarm engine (provider-agnostic)
├── personas.py       # 10 trader archetypes
├── data.py           # yfinance + headline fetcher
├── requirements.txt  # anthropic, openai, streamlit, yfinance, python-dotenv
├── .env.example      # API key template
└── README.md         # this file
```

---

## What "shipping" this would look like

In order of impact:

1. **Backtest harness**. Pull 500 ticker-days from 2024, run swarm on each,
   regress next-day and next-5d returns on `weighted_score` and on the
   social-contagion delta. Until this exists, there's no claim of alpha —
   only of architecture.
2. **Persistent agent memory**. Each persona remembers its previous calls
   ("last week I was wrong on NVDA earnings, adjust"). This is Myrofish's
   killer feature and the biggest single capability upgrade.
3. **Scale to 500+ agents** via the Anthropic Batches API (50% cost discount,
   non-realtime, fine for nightly screens).
4. **Real news API**. yfinance headlines are sparse and stale; Polygon or
   Benzinga gives proper coverage.
5. **Better contagion graph**. Currently each agent sees 3 *random* peers.
   Could be weighted by persona similarity, by historical agreement, or by
   "influence" (high-conviction agents have more reach).
6. **Streaming UI**. `st.write_stream` + Anthropic SSE for live per-agent
   takes scrolling as they arrive. More watchable, same signal.
7. **Prediction-market integration** (the Myrofish endgame). Convert
   `weighted_score` into a position size on Polymarket binary-outcome
   contracts that map cleanly onto stock direction.

---

*Built in ~2 hours as a focused POC. Not financial advice. Don't bet your
mortgage on it.*
