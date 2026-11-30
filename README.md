# Part 107 Field Ops

**[Live Demo](https://part107-drone-faq.streamlit.app)** | **[GitHub CI](https://github.com/macd3412/part107-rag/actions)**

A zero-framework **Agentic RAG + Live Preflight Copilot** for U.S. FAA small unmanned aircraft operations—built with pure Python (`numpy`, `rank-bm25`, `requests`, and `pypdf`). Combines **14 CFR Part 107 / Part 89 / AC 107-2A** retrieval with **live GPS TFR boundary checks** (`tfr.faa.gov`) and **live METAR aviation weather** (`aviationweather.gov`).

## Why Part 107 Field Ops? & Estimated Impact
As a drone pilot navigating FAA rules in the field, compliance questions rarely map to a single paragraph. Pilots ask scenario-based questions combining night lighting (`§ 107.29`), operations over people (`Subpart D`), Remote ID (`Part 89`), active TFRs (`§ 107.47`), and weather minimums (`§ 107.51`).

- **Latency vs. Estimated Manual Lookup:** Measured average query time is **2.14 seconds** across 150 benchmark queries, compared to an **estimated** ~10-minute manual lookup across eCFR, 100-page FAA PDFs, TFR maps, and METARs (~9.96 minutes estimated savings per lookup).
- **Estimated Team Time Savings (20-pilot team, 50 weeks/yr):** **~83 hours/year** at 0.5 lookups/pilot/week, or **~166 hours/year** (~4 workweeks) at 1 lookup/pilot/week (based on the 10-minute manual baseline assumption).
- **Compliance Risk Reduction:** Verified **94% recall**, **93% citation accuracy**, and **96% LLM-judged out-of-scope refusal** (23/24; 92% by keyword grading) on 150 unseen questions—reducing the risk of misreading or missing applicable rules before flight.

## Data Sources & Live Tools
- **14 CFR Part 107, Part 89 & Cross-Referenced Sections (137 chunks):** Official eCFR XML (`§ 48.15`, `§ 61.56`, `§ 91.17`, `§§ 91.137–91.145`) parsed at section boundaries with subpart breadcrumbs.
- **FAA Advisory Circular AC 107-2A (238 chunks):** Extracted from the official FAA PDF (**375 total chunks**).
- **Live FAA TFR Geospatial Tool (`src/tools/tfr.py`):** Queries `tfr.faa.gov` GeoJSON polygons (`TFR:V_TFR_LOC`) with point-in-polygon and Haversine distance math (30-mile radius, state fallback).
- **Live Aviation Weather Tool (`src/tools/weather.py`):** Queries `aviationweather.gov` METAR JSON by ICAO code or nearest GPS stations against `§ 107.51(c)–(d)` minimums.

## Evaluation & Tests

| Pipeline Iteration (50-Question Dev Set) | Retrieval Recall | Citation Accuracy | Refusal Guardrails |
| :--- | :--- | :--- | :--- |
| **1. Baseline Hybrid RRF** | 68% (32/47) | 74% (35/47) | 100% (3/3) |
| **2. Source-Balanced (4 CFR + 1 AC)** | 85% (40/47) | 87% (41/47) | 100% (3/3) |
| **3. Agentic Multi-Step RAG** | **98% (46/47)** | **96% (45/47)** | **100% (3/3)** |

**150-Question Unseen Expansion Benchmark (Before vs. After Guardrail Fix):**  
Comprises 120 in-scope questions + 6 boundary out-of-scope questions that map to a Part 107 exclusion/rule (`Q183`, `Q184`, `Q194`, `Q195`, `Q196`, `Q200` = **126** section-graded items) and **24** pure out-of-scope refusal checks:

| 150-Question Run | Retrieval Recall | Citation Accuracy | Refusal Guardrails | Avg Time |
| :--- | :--- | :--- | :--- | :--- |
| **Before (Initial Agentic Prompt)** | 94% (118/126) | 94% (118/126) | 33% (8/24) | 2.90s |
| **After (Strict Grounding Prompt)** | 91% (115/126) | 88% (111/126) | **92% (22/24)** | **2.35s** |
| **Iteration 4 (AC Heading Breadcrumbs)** | **94% (119/126)** | **93% (117/126)** | **96% (23/24, LLM-judged)** | **2.14s** |

- **Intentional Safety-Over-Coverage Trade-Off:** I chose safety over coverage on purpose—tightening the grounding prompt stopped pretraining leaks (raising refusals from **33% to 92%** after fixing `evaluate.py` to recognize `Q180`'s *"do not specifically address"* phrasing) in exchange for a small drop in citation accuracy (**94% to 88%**) and recall (**94% to 91%**). In a compliance tool, refusing cleanly beats guessing from outside memory. In Iteration 4, prefixing `AC 107-2A` chunks with chapter and section breadcrumbs recovered that lost coverage (**94% recall**, **93% citation**) while keeping the **96%** LLM-judged refusal rate and cutting average latency to **2.14s**.
- **By Difficulty (Iteration 4):** Easy `92%` (37/40) · Medium `94%` (48/51) · Hard `91%` (32/35)
- **Refusal Grading & Remaining Miss (`Q171`):** Under keyword grading (`--judge keyword`), strict grounding hit `92%` (22/24, with `Q171` and `Q185` flagged). Adding an LLM-as-a-judge refusal grader (`--judge llm`) confirmed `23/24` (`96%`) pass—`Q185` safely cites Part 107 hazmat/reckless-operation rules without inventing outside statutes, leaving only `Q171` (5.8 GHz FCC) where `AC 107-2A` briefly mentions unlicensed 5.8 GHz operation.
- **Automated Checks:** `pytest` unit tests + `ruff check .` clean via GitHub Actions CI.

## Quickstart & Running Tests

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    echo "GEMINI_API_KEY=your_api_key_here" > .env
    streamlit run streamlit_app.py

    pytest                        # Offline unit tests (including TFR & METAR mocks)
    ruff check .                  # Lint checks
    python -m src.eval.evaluate   # End-to-end RAG evaluation (uses GEMINI_API_KEY)

## Disclaimer
Educational engineering portfolio project only—not official FAA or legal guidance. Always verify current regulations, official NOTAMs, weather, and airspace authorizations (such as LAANC) before flying.
