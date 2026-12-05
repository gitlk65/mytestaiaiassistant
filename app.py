import base64
import hashlib
import streamlit as st
from google import genai
from pypdf import PdfReader

st.set_page_config(
    page_title="Interview Copilot Prototype",
    page_icon="🦜",
    layout="wide",
)

st.title("🦜 Real-Time AI Interview Assistant")
st.caption(
    "Record your question and press Stop. The audio is submitted automatically "
    "and the answer starts appearing as soon as Gemini returns its first text."
)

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

### Short Bullet Points
- <Point 1: short spoken bullet (max 15 words, first-person "I")>
- <Point 2: short spoken bullet (max 15 words)>
- <Point 3: short spoken bullet (max 15 words)>
- <Point 4: short spoken bullet (max 15 words)>
- <Point 5: short spoken bullet (max 15 words)>

### Spoken Elaboration (Point-by-Point)
- **Point 1:** <Clear, natural spoken elaboration covering core mechanics/concept>
- **Point 2:** <Clear, natural spoken elaboration covering architecture, flow, or implementation>
- **Point 3:** <Clear, natural spoken elaboration covering trade-offs, edge cases, or scaling>

### Code, Syntax & Example
<Clean syntax/code block plus a concrete input -> output or real-world example>

Rules for Technical Deep-Dive:
- Always output **Short Bullet Points** FIRST with strictly **5 bullet points** so the candidate can start speaking immediately.
- Follow with **Spoken Elaboration (Point-by-Point)** formatted as **3 separate bullet points** (`- **Point 1:** ...`, `- **Point 2:** ...`, `- **Point 3:** ...`), each on its own line in natural, first-person spoken phrasing.
- End with **Code, Syntax & Example** containing a well-formatted fenced code block and a concrete example.
- Bold key terms, functions, and metrics for fast scanning.
- Keep responses concise, practical, and free of introductory filler; build on prior session turns when relevant.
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
