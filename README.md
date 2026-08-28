# 🧑‍⚖️ PromptWars: Multi-Agent Candidate Evaluation

**An evidence-grounded, debate-driven hiring evaluation system — no black-box scores, no silent averaging.**

Every verdict this system produces traces back to an exact quote. Every
disagreement between agents is surfaced, not hidden. And when one agent
changes its mind mid-debate, you see it happen — with the exact evidence
that caused it.

---

## Overview

PromptWars evaluates a candidate by running **6 independent LLM agents**
in a structured pipeline: one to extract facts, four to judge from
different professional angles in parallel, and one to referee a
simulated debate between them and issue a final, weighted decision.

```
Resume + Transcript
        │
        ▼
 [1] Profile Extractor  →  clean structured JSON of facts & claims
        │
        ├──────────────┬──────────────┬──────────────┐
        ▼              ▼              ▼              ▼
 [2] Technical    [3] HR/Culture  [4] Skeptic    [5] Hiring Manager
     Agent            Agent           Agent          Agent
   (independent, parallel, no agent sees another's output)
        │              │              │              │
        └──────────────┴──────────────┴──────────────┘
                        ▼
         [6] Debate Supervisor Agent
   simulates cross-agent debate → forces at least one
   explicit "mind-change" moment → weighs evidence
   (not scores) → final recommendation + confidence
                        ▼
          Streamlit UI: badges, quote blockquotes,
          mind-change highlight, downloadable report
```

---

## The 6-Agent Pipeline in Detail

| # | Agent | Role & System Prompt Directive | Key Rule / Guardrail |
|---|---|---|---|
| **1** | **Profile Builder** (`PROFILE_BUILDER_PROMPT`) | Factual extraction engine. Converts raw resume & transcript into structured JSON. | **Strictly no evaluation.** Every claimed skill and experience must cite an exact verbatim source quote. Missing fields become `null`. |
| **2** | **Technical Agent** (`TECHNICAL_AGENT_PROMPT`) | Evaluates technical competence, system design depth, and problem-solving substance. | Requires exact quote backing for all scores (1-5). Distinguishes claimed skill vs. demonstrated skill. |
| **3** | **HR / Culture Agent** (`HR_AGENT_PROMPT`) | Assesses communication clarity, collaboration/teamwork evidence, and observable consistency. | Evaluates observable answers vs. rehearsed buzzwords. Does not speculate on personality without transcript proof. |
| **4** | **Skeptic Agent** (`SKEPTIC_AGENT_PROMPT`) | Adversarial check hunting for contradictions, unverified metrics, vague deflections, and scope inflation. | Rates severity (Low/Med/High). Also validates claims that held up under scrutiny to prevent fabricated skepticism. |
| **5** | **Hiring Manager** (`HIRING_MANAGER_PROMPT`) | Measures practical role fit against specific job requirements, seniority leveling, and 90-day contribution readiness. | Evaluates specific role requirements rather than general talent. Divorces generic impressiveness from true role fit. |
| **6** | **Debate Supervisor** (`DEBATE_SUPERVISOR_PROMPT`) | Synthesizes all 4 agent reports into a cross-agent debate, tracks position adjustments, and issues the executive decision. | **No numerical averaging.** Weighs evidence quality and confidence levels. Surfaces unresolved disagreements explicitly. |

---

## Key Innovations & Judge-Facing Features

### 1. Evidence-Grounded Verdicts (Zero Hallucination Policy)
- No score or flag exists in isolation. Every rating must cite an exact verbatim quote from the transcript or resume.
- All quotes are prominently formatted in Markdown blockquotes (`> "quote"`) for instant visual verification.

### 2. Mandatory Mind-Change Detection
- During the debate simulation, at least one agent is required to directly respond, challenge, or adjust its position based on another agent's evidence.
- The UI features a dedicated **Mind-Change Highlight Container** (`extract_mind_change_moment()`) inside the debate expander, allowing judges to immediately verify dynamic reasoning without wading through the full dialogue script.

### 3. Non-Averaged Evidence Weighing
- Traditional hiring software averages numbers (e.g. `(5 + 5 + 1 + 4) / 4 = 3.75`), hiding critical red flags.
- PromptWars evaluates **evidence strength and severity**. A high-confidence red flag from the Skeptic Agent on unverified claims outweighs a medium-confidence positive read.

### 4. Candidate B Edge-Case Resilience
- Built with defensive programming (`safe_get`, `safe_list`, and comprehensive `try-except` JSON recovery).
- Incomplete, vague, or malformed candidate profiles render clear fallback warnings (`"Not Stated"`, `"Insufficient Evidence"`) without crashing or misaligning columns.

### 5. Instant Markdown Report Export
- A single click on **"📄 Download Full Evaluation Report"** outputs a self-contained, beautifully formatted Markdown file containing the complete profile, 4 agent summaries, debate highlights, final recommendation, strengths, concerns, and weighing rationale.

---

## Quickstart & Installation

### 1. Prerequisites
- Python 3.10+
- Google GenAI API Key ([Get one at Google AI Studio](https://aistudio.google.com/apikey))

### 2. Clone / Setup Directory
```bash
cd D:\Promptwars
```

### 3. Install Dependencies
```bash
pip install streamlit google-genai python-dotenv
```

### 4. Set Environment Variables
Create a `.env` file in `D:\Promptwars\.env`:
```env
GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere
```
*(Alternatively, enter your API key directly into the Streamlit sidebar at runtime).*

### 5. Launch the Application
```bash
streamlit run Promptwars_basefile.py
```

---

## Live Demo Walkthrough (For Hackathon Judges)

### Demo Preset 1: Candidate A (Strong Fit — Senior Backend Engineer)
1. In the sidebar, click **"Load Candidate A (Strong Fit)"**.
2. Click **"🚀 Run Candidate Evaluation Pipeline"**.
3. **Observe**:
   - Step 1: Extracts candidate profile and skills with exact source quotes.
   - Step 2: 4 parallel agent columns render detailed technical, cultural, and role-fit breakdowns.
   - Step 3: Debate Expander reveals cross-agent discourse and highlights the **Mind-Change Moment** where the Technical Agent refines its score in response to Skeptic feedback.
   - Step 4: Executive Decision Report displays a vibrant **Strong Hire** badge with High Confidence and concrete weighing rationale.

### Demo Preset 2: Candidate B (Edge-Case — Sparse / Ambiguous Lead AI Candidate)
1. In the sidebar, click **"Load Candidate B (Sparse / Edge-Case)"**.
2. Click **"🚀 Run Candidate Evaluation Pipeline"**.
3. **Observe**:
   - The pipeline handles sparse inputs cleanly with zero exceptions or layout breaks.
   - The Skeptic Agent catches unverified GPU and CUDA claims.
   - The final decision reflects a **Lean No-Hire / No-Hire** with clear unresolved disagreement notes.

---

## Project Structure

```text
D:\Promptwars\
├── .env                      # API keys (GEMINI_API_KEY)
├── prompts.py                # 6 modular, production-grade system prompts
├── Promptwars_basefile.py    # Streamlit frontend & multi-agent orchestration engine
└── README.md                 # Complete documentation & judging guide
```

---

## Tech Stack & Architecture

- **Frontend Framework**: [Streamlit](https://streamlit.io/) (Custom CSS styling, reactive metric cards, dynamic tabs & expanders)
- **AI Orchestration**: Official [`google-genai` SDK](https://github.com/googleapis/python-genai) (`from google import genai`, `types.GenerateContentConfig`)
- **Foundation Models**: `gemini-3.7-flash` / `gemini-2.5-flash` (High-speed multi-agent inference)
- **Concurrency**: Python `concurrent.futures.ThreadPoolExecutor` for parallel 4-agent evaluation runs
---
###To run this project, 
add your GenAI API key to .streamlit/secrets.toml.
---