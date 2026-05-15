"""FishTank — Myrofish-style multi-agent swarm sentiment forecaster for stocks.

Streamlit UI: enter a ticker, watch 50 AI trader personas debate it, see
emergent consensus. Supports Anthropic (claude-haiku-4-5) or NVIDIA NIM.
"""

from __future__ import annotations

import asyncio
import os
from collections import defaultdict

import streamlit as st
from dotenv import load_dotenv

from data import fetch_snapshot
from personas import PERSONAS
from simulator import run_swarm, NVIDIA_DEFAULT_MODEL


load_dotenv()


st.set_page_config(
    page_title="FishTank — Swarm Sentiment Forecaster",
    page_icon="🐟",
    layout="wide",
)


# --- HEADER ---
st.title("🐟 FishTank")
st.caption(
    "Myrofish-style multi-agent swarm sentiment forecaster. "
    "Drop a ticker in the tank, watch 50 AI trader personas react, debate, "
    "and converge."
)


# --- SIDEBAR ---
with st.sidebar:
    st.header("Configuration")

    env_anthropic = os.environ.get("ANTHROPIC_API_KEY", "")
    env_nvidia = os.environ.get("NVIDIA_API_KEY", "")

    default_provider = "Anthropic" if env_anthropic else (
        "NVIDIA NIM" if env_nvidia else "Anthropic"
    )

    provider_choice = st.radio(
        "LLM Provider",
        ["Anthropic", "NVIDIA NIM"],
        index=0 if default_provider == "Anthropic" else 1,
        horizontal=True,
        help="Anthropic uses claude-haiku-4-5. NVIDIA NIM uses an open model via NVIDIA's OpenAI-compatible API.",
    )

    nvidia_model = NVIDIA_DEFAULT_MODEL

    if provider_choice == "Anthropic":
        provider = "anthropic"
        if env_anthropic:
            st.success("Anthropic key loaded from environment.")
            api_key = env_anthropic
        else:
            api_key = st.text_input(
                "ANTHROPIC_API_KEY",
                type="password",
                help="Set in .env or paste here. Not stored.",
            )
    else:
        provider = "nvidia"
        if env_nvidia:
            st.success("NVIDIA key loaded from environment.")
            api_key = env_nvidia
        else:
            api_key = st.text_input(
                "NVIDIA_API_KEY",
                type="password",
                help="Get a free key at build.nvidia.com. Not stored.",
            )
        nvidia_model = st.selectbox(
            "NIM Model",
            [
                "meta/llama-3.3-70b-instruct",
                "meta/llama-3.1-70b-instruct",
                "nvidia/llama-3.1-nemotron-70b-instruct",
                "mistralai/mixtral-8x22b-instruct-v0.1",
            ],
            index=0,
            help="Models available on the NVIDIA NIM free tier.",
        )

    st.markdown("---")
    agents_per_persona = st.slider(
        "Agents per persona",
        min_value=1,
        max_value=10,
        value=5,
        help=f"Total swarm size = this × {len(PERSONAS)} personas",
    )

    st.markdown("---")
    st.markdown("**The tank contains:**")
    for p in PERSONAS:
        st.markdown(f"- *{p.name}*")


# --- INPUT ---
col_in, col_btn = st.columns([4, 1])
with col_in:
    ticker = st.text_input(
        "Ticker symbol",
        value="NVDA",
        max_chars=10,
        help="Any US-listed ticker. Examples: NVDA, TSLA, AAPL, GME, PLTR",
    ).strip().upper()
with col_btn:
    st.write("")
    st.write("")
    run = st.button("🌊 Drop in tank", type="primary", use_container_width=True)


# --- RUN ---
if run:
    if not api_key:
        st.error(
            f"Need a {provider_choice} API key. "
            "Set it in .env or paste it in the sidebar."
        )
        st.stop()
    if not ticker:
        st.error("Enter a ticker symbol.")
        st.stop()

    with st.spinner(f"Fetching live data for {ticker}…"):
        try:
            snap = fetch_snapshot(ticker)
        except Exception as e:
            st.error(f"Couldn't load {ticker}: {e}")
            st.stop()

    # --- Snapshot display ---
    st.subheader(f"{snap.ticker} — {snap.name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Price", f"${snap.price:.2f}", f"{snap.pct_change:+.2f}%")
    m2.metric("Volume", f"{snap.volume:,}")
    if snap.market_cap:
        m3.metric("Market Cap", f"${snap.market_cap/1e9:.1f}B")
    if snap.pe_ratio:
        m4.metric("P/E", f"{snap.pe_ratio:.1f}")

    with st.expander("Recent headlines fed to the swarm", expanded=False):
        if snap.headlines:
            for h in snap.headlines[:6]:
                st.markdown(f"- **{h['title']}** — *{h.get('publisher', '?')}*")
        else:
            st.caption(
                "(no recent headlines available — agents will react to price only)"
            )

    # --- Run the swarm ---
    progress = st.progress(0.0)
    status = st.empty()

    def cb(msg: str, frac: float):
        status.markdown(f"**{msg}**")
        progress.progress(min(max(frac, 0.0), 1.0))

    try:
        result = asyncio.run(
            run_swarm(
                snapshot=snap,
                provider=provider,  # type: ignore[arg-type]
                api_key=api_key,
                agents_per_persona=agents_per_persona,
                nvidia_model=nvidia_model,
                progress_cb=cb,
            )
        )
    except Exception as e:
        st.error(f"Swarm crashed: {type(e).__name__}: {e}")
        st.stop()

    progress.progress(1.0)
    status.markdown(
        f"**Swarm done — {result['total_agents']} agents, 2 rounds, "
        f"`{result['provider']}/{result['model']}`.**"
    )

    # --- AGGREGATE ---
    st.markdown("---")
    st.subheader("🎯 Swarm Forecast")

    r1 = result["round1_summary"]
    r2 = result["summary"]

    score = r2["weighted_score"]
    if score > 1.5:
        verdict = "🚀 STRONG BULLISH"
        color = "#00b050"
    elif score > 0.3:
        verdict = "📈 Bullish"
        color = "#5cb85c"
    elif score < -1.5:
        verdict = "💀 STRONG BEARISH"
        color = "#c00000"
    elif score < -0.3:
        verdict = "📉 Bearish"
        color = "#d9534f"
    else:
        verdict = "😐 Neutral / Split"
        color = "#888"

    st.markdown(
        f"<div style='padding:20px; border-radius:10px; background-color:{color}22; "
        f"border-left:6px solid {color};'>"
        f"<h2 style='color:{color}; margin:0;'>{verdict}</h2>"
        f"<p style='margin:6px 0 0 0; color:#444;'>"
        f"Conviction-weighted score: <b>{score:+.2f}</b> (range −10 to +10)</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.write("")

    # Sentiment bars — Round 1 vs Round 2
    bar_col1, bar_col2 = st.columns(2)
    with bar_col1:
        st.markdown("**Round 1 (independent)**")
        st.progress(r1["bullish_pct"] / 100, text=f"🟢 Bullish: {r1['bullish_pct']:.0f}%")
        st.progress(r1["neutral_pct"] / 100, text=f"⚪ Neutral: {r1['neutral_pct']:.0f}%")
        st.progress(r1["bearish_pct"] / 100, text=f"🔴 Bearish: {r1['bearish_pct']:.0f}%")
    with bar_col2:
        st.markdown("**Round 2 (after social signal)**")
        st.progress(r2["bullish_pct"] / 100, text=f"🟢 Bullish: {r2['bullish_pct']:.0f}%")
        st.progress(r2["neutral_pct"] / 100, text=f"⚪ Neutral: {r2['neutral_pct']:.0f}%")
        st.progress(r2["bearish_pct"] / 100, text=f"🔴 Bearish: {r2['bearish_pct']:.0f}%")

    shift = r2["bullish_pct"] - r1["bullish_pct"]
    if abs(shift) >= 8:
        direction = "more bullish" if shift > 0 else "more bearish"
        st.info(
            f"💫 **Social contagion detected**: tank shifted {abs(shift):.0f}pp "
            f"{direction} after agents heard each other."
        )

    # --- AGENT TAKES ---
    st.markdown("---")
    st.subheader("🐠 Agent Takes (Round 2 — final positions)")

    by_persona = defaultdict(list)
    for t in result["round2"]:
        by_persona[t["persona_name"]].append(t)

    persona_order = [p.name for p in PERSONAS]
    for name in persona_order:
        takes = by_persona.get(name, [])
        if not takes:
            continue
        bull = sum(1 for t in takes if t["sentiment"] == "bullish")
        bear = sum(1 for t in takes if t["sentiment"] == "bearish")
        neut = sum(1 for t in takes if t["sentiment"] == "neutral")
        avg_conv = sum(t["conviction"] for t in takes) / len(takes)
        header = f"**{name}** — 🟢{bull} ⚪{neut} 🔴{bear} (avg conviction {avg_conv:.1f})"
        with st.expander(header, expanded=False):
            for t in takes:
                emoji = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}[t["sentiment"]]
                st.markdown(
                    f"{emoji} **conv {t['conviction']}** / *{t['horizon']}* — "
                    f"\"{t['reasoning']}\""
                )

    with st.expander("Raw simulation data (JSON)", expanded=False):
        st.json(result)

else:
    st.info(
        "👆 Pick a provider in the sidebar, enter a ticker, and drop it in the tank. "
        "Takes ~30–60 seconds for 50 agents × 2 rounds with parallel calls."
    )
    st.markdown(
        f"**How it works.** Inspired by Myrofish, this POC spawns "
        f"`{len(PERSONAS)} personas × N agents` AI traders calling **Anthropic "
        "(claude-haiku-4-5)** or **NVIDIA NIM (llama-3.3-70b)** in parallel. "
        "Round 1: independent reactions to live price + news. Round 2: each agent "
        "sees 3 neighbors' takes and updates. We measure (a) consensus, "
        "(b) conviction, and (c) how much social signal moved the tank — "
        "emergent behavior."
    )
