import base64
import hashlib
import io
import wave
import streamlit as st
from google import genai
from pypdf import PdfReader

st.set_page_config(
    page_title="Interview Copilot Prototype",
    page_icon="🦜",
    layout="wide",
)

st.title("🦜 Real-Time AI Interview Assistant")
st.caption("Click record, ask the question, and stop recording—the answer streams automatically.")

# --- SESSION STATE ---
if "history" not in st.session_state:
    st.session_state.history = []
if "last_interaction_id" not in st.session_state:
    st.session_state.last_interaction_id = None
if "last_processed_hash" not in st.session_state:
    st.session_state.last_processed_hash = None


@st.cache_data(show_spinner=False)
def build_cached_system_prompt(resume_snippet: str, jd_snippet: str, style: str) -> str:
    base_context = (
        f"Candidate Resume:\n{resume_snippet or 'General technical/professional background.'}\n\n"
        f"Target Role / JD:\n{jd_snippet or 'General engineering/technical role.'}"
    )

    if style == "Technical Deep-Dive":
        return f"""
You are a real-time technical interview copilot.
{base_context}

Format output strictly as:
**Question:** <transcribed technical question>
**Answer:**

### Spoken Elaboration (Point-by-Point)
- **Point 1:** <Detailed, clear explanation of the core concept or mechanics>
- **Point 2:** <Detailed, clear explanation of the architecture, process, or implementation>
- **Point 3:** <Detailed explanation of relevant methods, components, or technical considerations>
- **Point 4:** <Detailed explanation of trade-offs, limitations, edge cases, or performance>
- **Point 5:** <Detailed explanation of practical applications or a concrete real-world consideration>

### Code, Syntax & Example
<Clean syntax/code block plus a concrete input -> output or real-world example>

Rules for Technical Deep-Dive:
- Do not include **Short Bullet Points**.
- Provide **Spoken Elaboration (Point-by-Point)** as exactly **5 separate points**, each on its own line.
- Make each point slightly elaborated, informative, and easy to explain aloud; use natural, readable language.
- Do not force first-person phrasing. Present the answer directly and naturally.
- End with **Code, Syntax & Example** containing a well-formatted fenced code block and a concrete example when relevant.
- Bold key terms, functions, and metrics for fast scanning.
- Keep responses practical and free of introductory filler; build on prior session turns when relevant.
""".strip()

    style_rule = {
        "Concise Bullet Points (Fast Read)": "3–5 short scannable bullets (max 14 words each).",
        "STAR Method (Behavioral)": "Crisp Situation, Task, Action, Result bullets.",
    }.get(style, "Concise, spoken talking points.")

    return f"""
Fast real-time interview copilot.
{base_context}

Format strictly:
**Question:** <short transcribed question>
**Answer:**
<first-person ("I") spoken response>

Rules:
- {style_rule}
- Bold key metrics, tools, and action verbs.
- Build on prior session turns when relevant; avoid repeating prior stories unless asked.
- No filler text.
""".strip()


def get_generation_config(style: str) -> dict:
    if style == "Technical Deep-Dive":
        return {
            "thinking_level": "minimal",
            "max_output_tokens": 1500,
        }
    return {
        "thinking_level": "minimal",
        "max_output_tokens": 450,
    }
