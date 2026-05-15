# 🐟 FishTank — Myrofish-style Swarm Sentiment Forecaster

A small POC inspired by [Myrofish](https://github.com/666ghj) — the multi-agent
prediction engine that simulates 1000s of digital humans before making a
decision. FishTank does the same thing for stocks: spawn 50 AI trader personas,
drop them in a tank with live price + news, watch them debate and converge.

## The idea

Standard sentiment models give you one number. FishTank gives you a *crowd*:
ten distinct trader archetypes (retail FOMO, value investor, momentum quant,
permabear, contrarian, news junkie, tech optimist, technician, activist short,
boomer retiree), each replicated N times, all reacting in parallel.

- **Round 1** — each agent reacts independently to ticker + news.
- **Round 2** — each agent sees 3 random neighbors' takes and re-evaluates.

The shift between Round 1 and Round 2 measures **social contagion** — how much
the crowd moves when it can hear itself. That's the emergent signal.

## Architecture

```
yfinance (price + news)  ─┐
                          ├──▶ Persona × N async fan-out (claude-haiku-4-5)
10 trader personas       ─┘                │
                                            ▼
                                  Round 1 takes (JSON)
                                            │
                            shuffle ── neighbors ── ▼
                                  Round 2 takes (JSON)
                                            │
                                            ▼
                          conviction-weighted aggregate + UI
```

- `personas.py` — 10 trader archetypes
- `data.py` — yfinance live data + headlines
- `simulator.py` — async swarm engine using `AsyncAnthropic`, structured
  output via `output_config.format` (JSON schema), `claude-haiku-4-5`
- `app.py` — Streamlit UI

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env, paste your ANTHROPIC_API_KEY
streamlit run app.py
```

Open the URL Streamlit prints, type a ticker (e.g. `NVDA`), hit **🌊 Drop in tank**.

## Why Haiku 4.5

- $1/$5 per 1M tokens — 50 agents × 2 rounds × ~150 output tokens ≈ a few cents per ticker.
- Low latency — fan-out 50 parallel calls completes in 20-40s.
- Plenty smart for "react in character to a stock" — the diversity comes from
  the *personas*, not the model.

## What an interviewer should see

1. **Live data**: real yfinance prices + real headlines.
2. **Real emergent behavior**: Round 1 vs Round 2 sentiment shift, visible
   in two side-by-side progress bars.
3. **Per-agent transparency**: every agent's one-line take is inspectable.
4. **Async at scale**: 50+ Claude calls in parallel via `asyncio.gather`.
5. **Structured output**: JSON schema enforced on every agent response —
   no parsing hell.

## What this is NOT

- Not financial advice.
- Not 2,847 agents like the original Myrofish Polymarket bot — that's the
  obvious next step (run hundreds of Haiku calls, add memory, add sub-agent
  agencies). This is a 2-hour POC.
- Not backtested. Forecast quality is unvalidated.

## Next steps if you wanted to ship this

- **Memory** — persistent agent state across runs (Myrofish's killer feature).
- **Many more agents** — 500+ with batching for cost efficiency.
- **Polymarket / prediction market integration** — bet on the swarm.
- **Eval harness** — backtest against historical 1-day / 1-week returns.
- **Prompt caching** on the persona+market block once it exceeds Haiku's 4096-token cache minimum.
