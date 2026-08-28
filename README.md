# ⚔️ PromptWars: Multi-Agent AI Candidate Evaluation & Debate Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Google--Gemini-2.5%2FGenAI-green)](https://ai.google.dev/)

An enterprise-grade, multi-agent AI framework designed to simulate an autonomous, cross-examining hiring panel. Built to eliminate single-prompt LLM bias through zero-crosstalk persona isolation, adversarial debate, stance-change tracking, and evidence-weighed qualitative synthesis.

---

## 🌟 Core Architecture & Key Features

### 1. Zero-Crosstalk Persona Isolation (Stage 2)
Initial candidate assessments are executed in strict parallel isolation across four specialized agents:
- **Technical Lead Agent:** Evaluates system architecture, stack depth, and engineering scaling claims.
- **HR & Culture Fit Agent:** Evaluates leadership, mentorship capability, and teamwork signals.
- **Skeptic Agent:** Proactively identifies unverified claims, resume gaps, and potential failure modes.
- **Hiring Manager Agent:** Evaluates overall organizational fit and strategic execution capacity.

### 2. Adversarial Multi-Turn Debate & Cross-Examination (Stage 3)
- Agents cross-examine initial findings in multi-turn dialogue.
- Resolves conflicting opinions by demanding concrete transcript evidence.

### 3. Stance Revision & "Mind-Change" Detection Engine
- Integrated Regex & Natural Language parsing to detect explicit concessions (e.g., *"I stand corrected"*, *"I shift my stance"*).
- Visualizes real-time agent adaptation based on new evidence.

### 4. Candidate A vs Candidate B Head-to-Head Comparison Matrix (Bonus Feature)
- Comparative side-by-side evaluation matrix ranking candidates across Technical, Cultural, Risk, and Recommendation vectors.

### 5. Multi-Modal Audio Debate Synthesis (Bonus Feature)
- Text-to-Speech audio rendering allowing panel discussions to be listened to directly within the UI.

### 6. Evidence-Weighed Qualitative Synthesis (Stage 4)
- Prevents simplistic numerical averaging ($9/10 + 2/10 = 5.5$).
- Executive Agent synthesizes qualitative evidence, confidence scores, and deal-breaker risks into a final hiring recommendation.

---

## 🛠️ Tech Stack & SDKs

- **Language:** Python 3.10+
- **Frontend / Dashboard:** Streamlit
- **AI Core:** Google GenAI SDK (`google-genai`), Gemini 2.5
- **Audio Synthesis:** `gTTS`
- **Environment Management:** `python-dotenv`

---

## 🚀 Quickstart & Local Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/exodussupreme/PromptWars-MultiAgent-Evaluator.git](https://github.com/exodussupreme/PromptWars-MultiAgent-Evaluator.git)
   cd PromptWars-MultiAgent-Evaluator
