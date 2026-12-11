# 💅 Girl Math AI - AI tools that make the money math make sense.

A portfolio of small, runnable AI products — built with product discipline:
every project names its user and problem, ships with evals, and documents
its costs, risks, and limitations. Focus: **finance and product-building**.

## Projects
| # | Project | Capability it proves | Status |
|---|---------|---------------------|--------|
| 01 | [Chat with a 10-K](01_chat_with_10k/) | Agentic RAG with citations; "not found" instead of hallucinating | ✅ v1 + v2 upgrades live — sentence-aware chunking, answer-quality bar, sentence-trimmed snippets, summarized answers with verified citations, filing-language query expansion; live SEC EDGAR fetch by ticker; 26/26 tests passing |
| 02 | [Earnings Call Analyst](02_earnings_call_analyst/) | Single agent, structured output | ✅ v1 built — extractive structured report, cited to speaker segments; tests passing |
| 03 | [User Research Synthesizer](03_user_research_synthesizer/) | RAG over messy qualitative data | ✅ v1 built — interview notes / tickets clustered into counted themes with evidence quotes and grounded opportunities; 13/13 tests passing |
| 04 | Investment Research Team | Multi-agent team with a risk/critic agent | Planned |
| 05 | PRD Critic / Launch Intelligence | Multi-agent + web research | Planned |
| 06 | Fraud Investigation Agent (synthetic data) | Tools + human-in-the-loop | Planned |
| 07 | Always-on Earnings Radar | Scheduled / always-on agents | Planned |
| 08 | Trust & Evals Kit | Evals, cost/latency, citation checking | Planned |

## Rules for every project in this repo
- Clone and run in under 5 minutes; works without paid API keys where possible
- Public or synthetic data only — never an employer's data
- README is a mini case study: problem, user, architecture, evals, cost, risks
