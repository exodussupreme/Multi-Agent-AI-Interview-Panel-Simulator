"""
Promptwars_basefile.py
Multi-Agent Candidate Evaluation Pipeline built with Streamlit & Google GenAI SDK.

Phase 2 Architecture:
  1. Profile Builder Agent (JSON extraction with safe fallbacks)
  2. Parallel Multi-Agent Analysis (Technical, HR, Skeptic, Hiring Manager)
  3. Debate Supervisor Agent (Simulated debate + Mind-Change Detector + Final JSON Decision)
  4. Executive Decision Report (Prominent Badges, Quote Blockquotes, Safe Rendering & Full Markdown Export)
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

# Official Google GenAI SDK
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Import 6 system instructions from local prompts.py
from prompts import (
    DEBATE_SUPERVISOR_PROMPT,
    HIRING_MANAGER_PROMPT,
    HR_AGENT_PROMPT,
    PROFILE_BUILDER_PROMPT,
    SKEPTIC_AGENT_PROMPT,
    TECHNICAL_AGENT_PROMPT,
)

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom UI Styling
# -----------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="PromptWars: Multi-Agent Candidate Evaluation",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #1e2130;
        border: 1px solid #2e344e;
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 12px;
    }
    .custom-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    .badge-green {
        background-color: #1b5e20;
        color: #e8f5e9;
        border: 1px solid #2e7d32;
    }
    .badge-yellow {
        background-color: #f57f17;
        color: #fffde7;
        border: 1px solid #fbc02d;
    }
    .badge-red {
        background-color: #b71c1c;
        color: #ffebee;
        border: 1px solid #c62828;
    }
    .badge-gray {
        background-color: #424242;
        color: #eeeeee;
        border: 1px solid #616161;
    }
    .agent-card {
        border-radius: 8px;
        padding: 14px;
        border: 1px solid #3d4465;
        background-color: #131722;
        min-height: 380px;
    }
    blockquote {
        border-left: 3px solid #4fc3f7 !important;
        padding-left: 12px !important;
        color: #b0bec5 !important;
        font-style: italic !important;
        margin: 6px 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. Client & API Key Management
# -----------------------------------------------------------------------------
def get_api_key() -> Optional[str]:
    """Retrieve API key from session state, environment, or Streamlit secrets."""
    try:
        if "api_key_input" in st.session_state and st.session_state.api_key_input:
            return st.session_state.api_key_input.strip()
    except Exception:
        pass

    env_key = os.getenv("GEMINI_API_KEY")
    if env_key:
        return env_key.strip()

    try:
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return None


@st.cache_resource(show_spinner=False)
def get_genai_client(api_key: str) -> genai.Client:
    """Initialize and cache the official Google GenAI Client."""
    return genai.Client(api_key=api_key)


# -----------------------------------------------------------------------------
# 3. Robust Helper Utilities (Candidate B Resilience & Safe Access)
# -----------------------------------------------------------------------------
def safe_get(data: Any, key: str, default: Any = "Not Stated") -> Any:
    """
    Safely retrieve a key from a dictionary.
    Returns default if data is None, empty, or not a dict.
    Never raises an exception regardless of input shape.
    """
    if isinstance(data, dict):
        val = data.get(key, default)
        return default if val is None or val == "" else val
    return default


def safe_list(data: Any) -> List[Any]:
    """Ensure data is returned as a list; wrap dict/single item if needed."""
    if data is None:
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    return [data]


def clean_json_string(text: str) -> str:
    """Strip markdown code fences and extraneous text around JSON."""
    if not isinstance(text, str):
        return "{}"
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def parse_json_safely(raw_text: str, agent_name: str = "Agent") -> Dict[str, Any]:
    """
    Safely parse JSON with try-except wrapping to prevent crashes on malformed output.
    Displays an error callout with expandable raw output upon decode error.
    """
    if not raw_text or not isinstance(raw_text, str):
        return {}

    cleaned = clean_json_string(raw_text)
    try:
        parsed_data = json.loads(cleaned)
        if isinstance(parsed_data, dict):
            return parsed_data
        elif isinstance(parsed_data, list):
            return {"items": parsed_data}
        return {"raw_output": parsed_data}
    except (json.JSONDecodeError, TypeError) as e:
        st.error(f"⚠️ Could not parse {agent_name} output as JSON. Showing raw output below.")
        with st.expander(f"Raw {agent_name} output (unparsed)"):
            st.text(raw_text)
        return {}  # safe empty fallback, do not crash downstream rendering


def call_agent(
    client: genai.Client,
    model_name: str,
    system_instruction: str,
    prompt_content: str,
    temperature: float = 0.2,
) -> str:
    """Invoke a single Gemini agent with strict system instruction."""
    try:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=4096,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt_content,
            config=config,
        )
        return response.text if (response and response.text) else ""
    except APIError as e:
        return f"⚠️ API Error [{e.code}]: {e.message}"
    except Exception as e:
        return f"⚠️ Execution Error: {str(e)}"


# -----------------------------------------------------------------------------
# 4. Phase 2 Requirement 1: Mind-Change Highlight Helper
# -----------------------------------------------------------------------------
import re
from typing import Optional

def extract_mind_change_moment(debate_text: str) -> Optional[str]:
    """
    Searches the debate transcript text for the dialogue turn where an agent
    explicitly changes or revises its stated position.
    Returns ONLY the specific paragraph/turn containing the change.
    """
    if not debate_text or not isinstance(debate_text, str):
        return None

    # Explicit mind-change cue phrases
    cue_patterns = [
        r"I\s+change\s+my\s+mind",
        r"I\s+revise\s+my\s+stance",
        r"change(?:d)?\s+my\s+mind",
        r"revis(?:e|ing)\s+(?:my|the|our)\s+stance",
        r"that\s+changes\s+my",
        r"on\s+reflection",
        r"concede\s+that",
        r"shift(?:ing|s)?\s+my\s+stance",
    ]
    compiled_regex = re.compile(r"|".join(cue_patterns), re.IGNORECASE)

    # Split the transcript cleanly by paragraphs (double newlines)
    # This avoids complex speaker-name regex failures
    paragraphs = re.split(r'\n\s*\n', debate_text.strip())

    # Search for the paragraph containing the mind-change pattern
    for para in paragraphs:
        clean_para = para.strip()
        # Strip markdown before regex search to prevent **bold** from breaking the match
        regex_target = re.sub(r"[*_`~#]", "", clean_para) 
        
        if regex_target and compiled_regex.search(regex_target):
            return clean_para  # Return ONLY the matching paragraph

    return None


def parse_supervisor_output(supervisor_text: str) -> Tuple[str, Dict[str, Any]]:
    """Split Debate Supervisor output into Part 1 (Debate) and Part 2 (Final JSON)."""
    if not supervisor_text:
        return "No debate output generated.", {}

    part1_debate = supervisor_text
    part2_json: Dict[str, Any] = {}

    if "## Part 2:" in supervisor_text or "## Part 2" in supervisor_text:
        parts = re.split(r"##\s*Part\s*2[:\w\s]*", supervisor_text, maxsplit=1)
        part1_debate = parts[0].replace("## Part 1: Simulated Debate", "").strip()
        raw_json = parts[1].strip() if len(parts) > 1 else "{}"
        part2_json = parse_json_safely(raw_json, agent_name="Debate Supervisor")
    else:
        json_match = re.search(r"\{[\s\S]*\}", supervisor_text)
        if json_match:
            part2_json = parse_json_safely(json_match.group(0), agent_name="Debate Supervisor")
            part1_debate = supervisor_text.replace(json_match.group(0), "").strip()

    return part1_debate, part2_json


# -----------------------------------------------------------------------------
# 5. Phase 2 Requirement 3: Full Report Export Builder
# -----------------------------------------------------------------------------
def build_export_report(
    profile_data: Dict[str, Any],
    technical_data: str,
    hr_data: str,
    skeptic_data: str,
    hiring_manager_data: str,
    debate_text: str,
    final_report_json: Dict[str, Any],
) -> str:
    """
    Assembles a complete Markdown-formatted evaluation report string.
    Strictly follows required headers in exact order with safe field access.
    """
    basic_info = profile_data.get("basic_info", {}) if isinstance(profile_data, dict) else {}
    name = safe_get(basic_info, "name", "Not Stated")
    role = safe_get(basic_info, "current_role", "Not Stated")
    years = safe_get(basic_info, "years_experience", "Not Stated")
    
    # Education list extraction
    edu_list = safe_list(profile_data.get("education", [])) if isinstance(profile_data, dict) else []
    edu_formatted = []
    for ed in edu_list:
        if isinstance(ed, dict):
            deg = safe_get(ed, "degree", "Degree")
            inst = safe_get(ed, "institution", "Institution")
            src = safe_get(ed, "source", "source")
            edu_formatted.append(f"- **{deg}** — {inst} (`{src}`)")
        elif isinstance(ed, str):
            edu_formatted.append(f"- {ed}")
    edu_text = "\n".join(edu_formatted) if edu_formatted else "- Not Stated"

    # Skills list extraction
    skills_list = safe_list(profile_data.get("skills_claimed", [])) if isinstance(profile_data, dict) else []
    skills_formatted = []
    for s in skills_list:
        if isinstance(s, dict):
            sk_name = safe_get(s, "skill", "Skill")
            sk_src = safe_get(s, "source", "source")
            sk_quote = safe_get(s, "source_quote", "")
            skills_formatted.append(f"- **{sk_name}** (`{sk_src}`): \"{sk_quote}\"")
        elif isinstance(s, str):
            skills_formatted.append(f"- {s}")
    skills_text = "\n".join(skills_formatted) if skills_formatted else "- Not Stated"

    # Mind-change extraction
    mind_change = extract_mind_change_moment(debate_text)
    debate_highlights = mind_change if mind_change else "No explicit mind-change moment detected"

    # Final decision details
    rec = safe_get(final_report_json, "final_recommendation", "Insufficient Evidence")
    conf = safe_get(final_report_json, "confidence_level", "Medium")
    conf_just = safe_get(final_report_json, "confidence_justification", "Not Stated")

    # Strengths
    strengths_raw = safe_list(final_report_json.get("strengths", []))
    strengths_lines = []
    for s in strengths_raw:
        if isinstance(s, dict):
            pt = safe_get(s, "point", "Strength point")
            agents = ", ".join(safe_list(s.get("supporting_agent(s)", []))) or "Not Stated"
            quote = safe_get(s, "evidence_quote", "No quote provided")
            strengths_lines.append(f"- **{pt}** (Cited by: {agents})\n  > \"{quote}\"")
        elif isinstance(s, str):
            strengths_lines.append(f"- {s}")
    strengths_text = "\n".join(strengths_lines) if strengths_lines else "- None reported"

    # Concerns
    concerns_raw = safe_list(final_report_json.get("concerns", []))
    concerns_lines = []
    for c in concerns_raw:
        if isinstance(c, dict):
            pt = safe_get(c, "point", "Concern point")
            agents = ", ".join(safe_list(c.get("supporting_agent(s)", []))) or "Not Stated"
            sev = safe_get(c, "severity", "Medium")
            quote = safe_get(c, "evidence_quote", "No quote provided")
            concerns_lines.append(f"- **{pt}** [Severity: {sev}] (Flagged by: {agents})\n  > \"{quote}\"")
        elif isinstance(c, str):
            concerns_lines.append(f"- {c}")
    concerns_text = "\n".join(concerns_lines) if concerns_lines else "- None reported"

    # Unresolved Disagreements
    disagreements_raw = safe_list(final_report_json.get("unresolved_disagreements", []))
    disagreement_lines = []
    for d in disagreements_raw:
        if isinstance(d, dict):
            topic = safe_get(d, "topic", "Topic")
            positions = d.get("agent_positions", {})
            pos_strs = [f"  * {k}: {v}" for k, v in positions.items()] if isinstance(positions, dict) else []
            why = safe_get(d, "why_unresolved", "Not Stated")
            disagreement_lines.append(f"- **Topic:** {topic}\n" + "\n".join(pos_strs) + f"\n  * *Resolution Needed:* {why}")
        elif isinstance(d, str):
            disagreement_lines.append(f"- {d}")
    disagreements_text = "\n".join(disagreement_lines) if disagreement_lines else "None reported"

    weighing_rat = safe_get(final_report_json, "weighing_rationale", "Not Stated")

    report_md = f"""# Candidate Evaluation Report: {name}

## Candidate Profile Summary
- **Name:** {name}
- **Current Role:** {role}
- **Years of Experience:** {years}
- **Education:**
{edu_text}
- **Top Skills Claimed:**
{skills_text}

## Technical Agent Summary
{technical_data or "Insufficient Evidence"}

## HR / Culture Agent Summary
{hr_data or "Insufficient Evidence"}

## Skeptic Agent Summary
{skeptic_data or "Insufficient Evidence"}

## Hiring Manager Summary
{hiring_manager_data or "Insufficient Evidence"}

## Debate Highlights
{debate_highlights}

## Final Recommendation
- **Recommendation:** {rec}
- **Confidence Level:** {conf}
- **Confidence Justification:** {conf_just}

## Strengths
{strengths_text}

## Concerns
{concerns_text}

## Unresolved Disagreements
{disagreements_text}

## Evidence Weighing Rationale
{weighing_rat}
"""
    return report_md


# -----------------------------------------------------------------------------
# 6. Phase 2 Requirement 4: Visual Badge Helpers
# -----------------------------------------------------------------------------
def render_recommendation_badge(recommendation: str):
    """Render colored visual badge for hiring recommendation."""
    rec_clean = str(recommendation).strip()
    rec_lower = rec_clean.lower()

    if "strong hire" in rec_lower or (rec_lower == "hire" or "hire" in rec_lower and "no" not in rec_lower and "lean" not in rec_lower):
        badge_class = "badge-green"
    elif "lean hire" in rec_lower or "weak hire" in rec_lower:
        badge_class = "badge-yellow"
    elif "no-hire" in rec_lower or "no hire" in rec_lower or "lean no" in rec_lower:
        badge_class = "badge-red"
    else:
        badge_class = "badge-gray"

    st.markdown(
        f"<div><span class='custom-badge {badge_class}'>🎯 {rec_clean or 'Not Stated'}</span></div>",
        unsafe_allow_html=True,
    )


def render_confidence_badge(confidence: str):
    """Render colored visual badge for confidence level."""
    conf_clean = str(confidence).strip()
    conf_lower = conf_clean.lower()

    if "high" in conf_lower:
        badge_class = "badge-green"
    elif "med" in conf_lower:
        badge_class = "badge-yellow"
    elif "low" in conf_lower:
        badge_class = "badge-red"
    else:
        badge_class = "badge-gray"

    st.markdown(
        f"<div><span class='custom-badge {badge_class}'>📊 Confidence: {conf_clean or 'Medium'}</span></div>",
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 7. Sidebar Controls & Demo Preset Loaders
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚖️ Evaluation Engine")

    active_key = get_api_key()
    if not active_key:
        st.warning("🔑 No GEMINI_API_KEY detected.")
        user_key = st.text_input(
            "Gemini API Key",
            type="password",
            key="api_key_input",
            help="Provide your Google GenAI API key.",
        )
        if user_key:
            active_key = user_key
            st.rerun()
    else:
        st.success("✅ GenAI Key Authenticated")

    st.markdown("---")

    model_choice = st.selectbox(
        "🧠 Model Selector",
        options=["gemini-3.7-flash", "gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro"],
        index=0,
        help="Fast, low-latency models for concurrent agent workflows.",
    )

    st.markdown("---")
    st.markdown("### 📋 Demo Presets")

    # Candidate A Preset (Strong Backend Engineer)
    if st.button("Load Candidate A (Strong Fit)", use_container_width=True):
        st.session_state.jd_input = (
            "Senior Backend Engineer (Python/Go)\nRequirements:\n"
            "- 5+ years experience building distributed systems\n"
            "- Deep knowledge of PostgreSQL, Redis, Kubernetes\n"
            "- Proven track record optimizing low-latency microservices\n"
            "- Strong communication and collaborative ownership"
        )
        st.session_state.resume_input = (
            "Alex Mercer - Senior Software Engineer\n"
            "Experience: 6 years at CloudScale Tech\n"
            "- Designed & deployed microservices handling 25k RPS using Go and PostgreSQL.\n"
            "- Reduced database query latency by 45% using Redis caching layers.\n"
            "Education: B.S. in Computer Science, State University\n"
            "Skills: Python, Go, Kubernetes, Redis, Docker, PostgreSQL."
        )
        st.session_state.transcript_input = (
            "Interviewer: Can you explain how you optimized query latencies?\n"
            "Alex: 'We analyzed Postgres slow query logs and noticed unindexed foreign keys and N+1 queries. "
            "I refactored the ORM queries, added partial indexes, and integrated a Redis read-through cache.'\n"
            "Interviewer: Have you managed cross-team incidents?\n"
            "Alex: 'Yes, during a Sev-1 outage, I led the triage war-room and coordinated between the SRE and product teams.'\n"
            "Interviewer: How do you handle disagreements on technical choices?\n"
            "Alex: 'I prefer writing short RFC docs with trade-off matrices rather than arguing on Slack.'"
        )
        st.rerun()

    # Candidate B Preset (Edge-Case / Sparse / Ambiguous)
    if st.button("Load Candidate B (Sparse / Edge-Case)", use_container_width=True):
        st.session_state.jd_input = (
            "Lead AI Infrastructure Engineer\nRequirements:\n"
            "- 8+ years distributed GPU cluster orchestration\n"
            "- Deep Triton, vLLM, and PyTorch kernel optimization\n"
            "- Production incident leadership under high SLA pressure"
        )
        st.session_state.resume_input = (
            "Jordan Lee\n"
            "Software Developer at TechCorp\n"
            "- Worked on AI stuff and models.\n"
            "- Helped team with cloud infrastructure and deployments.\n"
            "Skills: Python, AI, Cloud, Fast learner."
        )
        st.session_state.transcript_input = (
            "Interviewer: Tell us about your GPU cluster experience.\n"
            "Jordan: 'I basically used AWS EC2 instances and ran scripts when needed.'\n"
            "Interviewer: Have you tuned Triton or CUDA kernels?\n"
            "Jordan: 'I haven't written custom kernels directly, but I read documentation.'\n"
            "Interviewer: Can you describe a production incident you led?\n"
            "Jordan: 'Things mostly ran fine, our senior lead handled outages.'"
        )
        st.rerun()


# -----------------------------------------------------------------------------
# 8. UI Inputs (Job Description, Resume, Transcript)
# -----------------------------------------------------------------------------
st.title("⚖️ PromptWars: Multi-Agent Candidate Evaluation")
st.caption("Autonomous 6-Agent Candidate Assessment, Adversarial Debate & Mind-Change Verification")

col_jd, col_res, col_trx = st.columns(3)

with col_jd:
    st.subheader("1. Job Description")
    uploaded_jd = st.file_uploader("Upload JD (.txt)", type=["txt"], key="file_jd")
    default_jd = uploaded_jd.read().decode("utf-8") if uploaded_jd else st.session_state.get("jd_input", "")
    jd_text = st.text_area("Job Description", value=default_jd, height=220, placeholder="Paste requirements & scope...")

with col_res:
    st.subheader("2. Candidate Resume")
    uploaded_res = st.file_uploader("Upload Resume (.txt)", type=["txt"], key="file_res")
    default_res = uploaded_res.read().decode("utf-8") if uploaded_res else st.session_state.get("resume_input", "")
    resume_text = st.text_area("Resume Text", value=default_res, height=220, placeholder="Paste work history & skills...")

with col_trx:
    st.subheader("3. Interview Transcript")
    uploaded_trx = st.file_uploader("Upload Transcript (.txt)", type=["txt"], key="file_trx")
    default_trx = uploaded_trx.read().decode("utf-8") if uploaded_trx else st.session_state.get("transcript_input", "")
    transcript_text = st.text_area("Interview Transcript", value=default_trx, height=220, placeholder="Paste interview Q&A transcript...")

st.markdown("---")
run_btn = st.button("🚀 Run Candidate Evaluation Pipeline", type="primary", use_container_width=True)


# -----------------------------------------------------------------------------
# 9. Pipeline Execution Flow
# -----------------------------------------------------------------------------
if run_btn:
    if not active_key:
        st.error("⚠️ Please configure your `GEMINI_API_KEY` in `.env` or the sidebar.")
        st.stop()
    if not resume_text.strip() or not transcript_text.strip() or not jd_text.strip():
        st.warning("⚠️ Please provide Job Description, Resume, and Interview Transcript before running.")
        st.stop()

    client = get_genai_client(active_key)

    # CALL 1: Profile Builder Agent
    with st.status("🔍 Step 1/3: Extracting Verifiable Profile Facts...", expanded=True) as status:
        profile_builder_input = (
            f"### RESUME TEXT:\n{resume_text}\n\n"
            f"### INTERVIEW TRANSCRIPT:\n{transcript_text}"
        )
        raw_profile_output = call_agent(
            client=client,
            model_name=model_choice,
            system_instruction=PROFILE_BUILDER_PROMPT,
            prompt_content=profile_builder_input,
            temperature=0.0,
        )
        profile_json = parse_json_safely(raw_profile_output, agent_name="Profile Builder")
        st.session_state.profile_json = profile_json
        st.session_state.raw_profile = raw_profile_output
        status.update(label="✅ Step 1: Candidate Facts Extracted Successfully", state="complete", expanded=False)

    # CALLS 2-5: Parallel Persona Agents
    with st.status("👥 Step 2/3: Running 4 Independent Persona Agents in Parallel...", expanded=True) as status:
        eval_input_common = (
            f"### CANDIDATE STRUCTURED PROFILE (JSON):\n{json.dumps(profile_json, indent=2)}\n\n"
            f"### RAW INTERVIEW TRANSCRIPT:\n{transcript_text}"
        )
        hm_input = (
            f"### CANDIDATE STRUCTURED PROFILE (JSON):\n{json.dumps(profile_json, indent=2)}\n\n"
            f"### ROLE DESCRIPTION & REQUIREMENTS:\n{jd_text}\n\n"
            f"### RAW INTERVIEW TRANSCRIPT:\n{transcript_text}"
        )

        agent_tasks = {
            "Technical Agent": (TECHNICAL_AGENT_PROMPT, eval_input_common),
            "HR / Culture Agent": (HR_AGENT_PROMPT, eval_input_common),
            "Skeptic Agent": (SKEPTIC_AGENT_PROMPT, eval_input_common),
            "Hiring Manager Agent": (HIRING_MANAGER_PROMPT, hm_input),
        }

        agent_results = {}
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_agent = {
                executor.submit(call_agent, client, model_choice, prompt, inp, 0.2): name
                for name, (prompt, inp) in agent_tasks.items()
            }
            for future in as_completed(future_to_agent):
                agent_name = future_to_agent[future]
                agent_results[agent_name] = future.result()

        st.session_state.agent_results = agent_results
        status.update(label="✅ Step 2: All 4 Persona Evaluations Complete", state="complete", expanded=False)

    # CALL 6: Debate Supervisor Agent
    with st.status("⚖️ Step 3/3: Running Debate Supervisor & Final Synthesis...", expanded=True) as status:
        supervisor_input = (
            f"### 1. TECHNICAL AGENT REPORT:\n{agent_results.get('Technical Agent', '')}\n\n"
            f"### 2. HR / CULTURE AGENT REPORT:\n{agent_results.get('HR / Culture Agent', '')}\n\n"
            f"### 3. SKEPTIC AGENT REPORT:\n{agent_results.get('Skeptic Agent', '')}\n\n"
            f"### 4. HIRING MANAGER AGENT REPORT:\n{agent_results.get('Hiring Manager Agent', '')}"
        )

        supervisor_output = call_agent(
            client=client,
            model_name=model_choice,
            system_instruction=DEBATE_SUPERVISOR_PROMPT,
            prompt_content=supervisor_input,
            temperature=0.3,
        )
        debate_text, final_decision_json = parse_supervisor_output(supervisor_output)

        st.session_state.debate_text = debate_text
        st.session_state.final_decision_json = final_decision_json
        status.update(label="✅ Step 3: Debate Simulation & Final Report Generated", state="complete", expanded=False)


# -----------------------------------------------------------------------------
# 10. UI Display Results (Safe Rendering & Visual Enhancements)
# -----------------------------------------------------------------------------
if "profile_json" in st.session_state:
    profile = st.session_state.get("profile_json", {})
    if not isinstance(profile, dict):
        profile = {}

    # =========================================================================
    # SECTION 1: Extracted Candidate Profile Facts
    # =========================================================================
    st.markdown("## 👤 1. Extracted Candidate Profile Facts")
    basic = profile.get("basic_info", {}) if isinstance(profile.get("basic_info"), dict) else {}

    col_b1, col_b2, col_b3 = st.columns(3)
    with col_b1:
        st.metric("Candidate Name", safe_get(basic, "name", "Not Stated"))
    with col_b2:
        st.metric("Current Role", safe_get(basic, "current_role", "Not Stated"))
    with col_b3:
        years = safe_get(basic, "years_experience", None)
        st.metric("Years of Experience", f"{years} Years" if years is not None else "Not Stated")

    with st.expander("🔍 View Verifiable Facts & Claimed Skills Breakdown", expanded=False):
        tab_skills, tab_exp, tab_edu, tab_claims, tab_missing = st.tabs(
            ["Claimed Skills", "Experience", "Education", "Interview Claims", "Unverifiable / Missing"]
        )

        with tab_skills:
            skills = safe_list(profile.get("skills_claimed", []))
            if skills:
                for s in skills:
                    if isinstance(s, dict):
                        sk = safe_get(s, "skill", "Skill")
                        src = safe_get(s, "source", "source")
                        quote = safe_get(s, "source_quote", "No quote provided")
                        st.markdown(f"- **{sk}** (`{src}`):")
                        st.markdown(f"> \"{quote}\"")
                    else:
                        st.markdown(f"- {s}")
            else:
                st.info("No specific skills claimed in provided materials.")

        with tab_exp:
            experiences = safe_list(profile.get("experience", []))
            if experiences:
                for e in experiences:
                    if isinstance(e, dict):
                        role_str = safe_get(e, "role", "Role")
                        comp_str = safe_get(e, "company", "Company")
                        dur_str = safe_get(e, "duration", "Not Stated")
                        st.markdown(f"**{role_str}** at **{comp_str}** ({dur_str})")
                        for r in safe_list(e.get("responsibilities", [])):
                            st.markdown(f"  - {r}")
                        if e.get("source_quote"):
                            st.markdown(f"> \"{e.get('source_quote')}\"")
                    else:
                        st.markdown(f"- {e}")
            else:
                st.info("No work experience entries recorded.")

        with tab_edu:
            educations = safe_list(profile.get("education", []))
            if educations:
                for ed in educations:
                    if isinstance(ed, dict):
                        deg = safe_get(ed, "degree", "Degree")
                        inst = safe_get(ed, "institution", "Institution")
                        src = safe_get(ed, "source", "source")
                        st.markdown(f"- **{deg}** — {inst} (Source: `{src}`)")
                    else:
                        st.markdown(f"- {ed}")
            else:
                st.info("No education records found.")

        with tab_claims:
            claims = safe_list(profile.get("claims_made_in_interview", []))
            if claims:
                for c in claims:
                    if isinstance(c, dict):
                        cl = safe_get(c, "claim", "Claim")
                        eq = safe_get(c, "exact_quote", "")
                        ctx = safe_get(c, "context", "")
                        st.markdown(f"- **{cl}** ({ctx}):")
                        if eq:
                            st.markdown(f"> \"{eq}\"")
                    else:
                        st.markdown(f"- {c}")
            else:
                st.info("No explicit interview claims recorded.")

        with tab_missing:
            missing = safe_list(profile.get("unverifiable_or_missing", []))
            if missing:
                for m in missing:
                    st.markdown(f"- ⚠️ {m}")
            else:
                st.write("No unassessed or missing fields noted.")

    st.markdown("---")

    # =========================================================================
    # SECTION 2: 4 Persona Agent Reports Side-by-Side
    # =========================================================================
    st.markdown("## 👥 2. Persona Agent Independent Assessments")
    agent_results = st.session_state.get("agent_results", {})

    col_t, col_h, col_s, col_hm = st.columns(4)

    with col_t:
        st.markdown("### 💻 Technical")
        t_res = agent_results.get("Technical Agent")
        if t_res:
            st.markdown(f"<div class='agent-card'>{t_res}</div>", unsafe_allow_html=True)
        else:
            st.warning("Technical Agent did not return a usable response.")

    with col_h:
        st.markdown("### 🤝 HR / Culture")
        h_res = agent_results.get("HR / Culture Agent")
        if h_res:
            st.markdown(f"<div class='agent-card'>{h_res}</div>", unsafe_allow_html=True)
        else:
            st.warning("HR / Culture Agent did not return a usable response.")

    with col_s:
        st.markdown("### 🧐 Skeptic")
        s_res = agent_results.get("Skeptic Agent")
        if s_res:
            st.markdown(f"<div class='agent-card'>{s_res}</div>", unsafe_allow_html=True)
        else:
            st.warning("Skeptic Agent did not return a usable response.")

    with col_hm:
        st.markdown("### 👔 Hiring Manager")
        hm_res = agent_results.get("Hiring Manager Agent")
        if hm_res:
            st.markdown(f"<div class='agent-card'>{hm_res}</div>", unsafe_allow_html=True)
        else:
            st.warning("Hiring Manager Agent did not return a usable response.")

    st.markdown("---")

    # =========================================================================
    # SECTION 3: Multi-Agent Debate Simulation & Mind-Change Highlight
    # =========================================================================
    st.markdown("## 🎙️ 3. Multi-Agent Debate Simulation")
    debate_transcript_text = st.session_state.get("debate_text", "")

    with st.expander("💬 Agent Debate & Mind-Change Moments", expanded=True):
        if debate_transcript_text:
            st.markdown(debate_transcript_text)
        else:
            st.warning("No debate transcript available for this run.")

        st.markdown("---")
        # Requirement 1: Mind-Change Highlight Container
        mind_change = extract_mind_change_moment(debate_transcript_text)
        if mind_change:
            st.info(f"🔄 **Mind-Change Moment Detected**\n\n{mind_change}")
        else:
            st.warning("⚠️ No explicit mind-change moment was detected in this debate transcript.")

    st.markdown("---")

    # =========================================================================
    # SECTION 4: Prominent Final Executive Decision Report
    # =========================================================================
    st.markdown("## 🏆 4. Final Executive Decision Report")
    report = st.session_state.get("final_decision_json", {})
    if not isinstance(report, dict):
        report = {}

    rec = safe_get(report, "final_recommendation", "Insufficient Evidence")
    conf = safe_get(report, "confidence_level", "Medium")
    conf_just = safe_get(report, "confidence_justification", "Not Stated")

    # Requirement 4: Badges prominently at the top of Section 4
    col_badge1, col_badge2 = st.columns([1, 2])
    with col_badge1:
        st.markdown("#### Recommendation")
        render_recommendation_badge(rec)
    with col_badge2:
        st.markdown("#### Confidence Assessment")
        render_confidence_badge(conf)
        st.caption(f"**Justification:** {conf_just}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Strengths & Concerns Grid
    col_str, col_con = st.columns(2)
    with col_str:
        st.markdown("### ✅ Key Strengths")
        strengths = safe_list(report.get("strengths", []))
        if strengths:
            for s in strengths:
                if isinstance(s, dict):
                    pt = safe_get(s, "point", "Strength point")
                    agents_cited = ", ".join(safe_list(s.get("supporting_agent(s)", []))) or "Not Stated"
                    quote = safe_get(s, "evidence_quote", "")
                    st.markdown(f"- **{pt}** (Cited by: `{agents_cited}`)")
                    if quote:
                        st.markdown(f"> \"{quote}\"")
                else:
                    st.markdown(f"- {s}")
        else:
            st.info("No significant standalone strengths verified.")

    with col_con:
        st.markdown("### ⚠️ Major Concerns & Risks")
        concerns = safe_list(report.get("concerns", []))
        if concerns:
            for c in concerns:
                if isinstance(c, dict):
                    pt = safe_get(c, "point", "Concern point")
                    agents_cited = ", ".join(safe_list(c.get("supporting_agent(s)", []))) or "Not Stated"
                    sev = safe_get(c, "severity", "Medium")
                    quote = safe_get(c, "evidence_quote", "")
                    st.markdown(f"- **{pt}** `[Severity: {sev}]` (Flagged by: `{agents_cited}`)")
                    if quote:
                        st.markdown(f"> \"{quote}\"")
                else:
                    st.markdown(f"- {c}")
        else:
            st.success("No major red flags or critical risks reported.")

    # Unresolved Disagreements & Weighing Rationale
    st.markdown("### ⚖️ Unresolved Disagreements & Weighing Rationale")
    col_dis, col_rat = st.columns(2)

    with col_dis:
        disagreements = safe_list(report.get("unresolved_disagreements", []))
        if disagreements:
            for d in disagreements:
                if isinstance(d, dict):
                    topic = safe_get(d, "topic", "General Assessment")
                    st.markdown(f"**Topic:** {topic}")
                    positions = d.get("agent_positions", {})
                    if isinstance(positions, dict):
                        for agent_k, pos_v in positions.items():
                            st.markdown(f"- *{agent_k}:* {pos_v}")
                    why = safe_get(d, "why_unresolved", "Not Stated")
                    st.caption(f"**Resolution Needed:** {why}")
                else:
                    st.markdown(f"- {d}")
        else:
            st.write("All agents reached consensus with no open disagreements.")

    with col_rat:
        st.markdown("**Evidence Weighing Rationale:**")
        rationale = safe_get(report, "weighing_rationale", "Not Stated")
        st.info(rationale)

    st.markdown("---")

    # =========================================================================
    # Requirement 3: Final Report Export Feature
    # =========================================================================
    export_text = build_export_report(
        profile_data=profile,
        technical_data=agent_results.get("Technical Agent", ""),
        hr_data=agent_results.get("HR / Culture Agent", ""),
        skeptic_data=agent_results.get("Skeptic Agent", ""),
        hiring_manager_data=agent_results.get("Hiring Manager Agent", ""),
        debate_text=debate_transcript_text,
        final_report_json=report,
    )

    candidate_name = safe_get(
        profile.get("basic_info", {}) if isinstance(profile.get("basic_info"), dict) else {},
        "name",
        "candidate",
    )
    clean_name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(candidate_name))

    st.download_button(
        label="📄 Download Full Evaluation Report",
        data=export_text,
        file_name=f"candidate_evaluation_{clean_name}.md",
        mime="text/markdown",
        use_container_width=True,
    )