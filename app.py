import io
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

st.set_page_config(
    page_title="Interview Copilot Prototype",
    page_icon="🦜",
    layout="wide",
)

st.title("🦜 Real-Time AI Interview Assistant")
st.caption("Record the question, press Stop, and stream the answer.")

# --- SESSION STATE ---
if "history" not in st.session_state:
    st.session_state.history = []
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None


@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(
        [page.extract_text() for page in reader.pages if page.extract_text()]
    )


@st.cache_data(show_spinner=False)
def build_system_prompt(resume_snippet: str, jd_snippet: str, style: str) -> str:
    base_context = (
        f"Resume:\n{resume_snippet or 'General technical background.'}\n\n"
        f"Role/JD:\n{jd_snippet or 'General technical role.'}"
    )

    if style == "Technical Deep-Dive":
        return f"""
You are a real-time technical interview copilot.
{base_context}

Output format:
**Question:** <brief transcribed question>
**Answer:**

### Spoken Elaboration (Point-by-Point)
- **Point 1:** <Natural, readable, well-elaborated point>
- **Point 2:** <Natural, readable, well-elaborated point>
- **Point 3:** <Natural, readable, well-elaborated point>
- **Point 4:** <Natural, readable, well-elaborated point>
- **Point 5:** <Natural, readable, well-elaborated point>

### Code, Syntax & Example
<Fenced code block + concrete input/output or real-world example>

Rules:
- Do NOT include Short Bullet Points.
- Provide 5 elaborated points in natural, readable prose (do NOT force first-person "I").
- Bold key terms and functions. No filler intro or outro.
""".strip()

    style_rule = {
        "Concise Bullet Points (Fast Read)": "3–5 short bullets (max 14 words each).",
        "STAR Method (Behavioral)": "Concise Situation, Task, Action, Result bullets.",
    }.get(style, "Concise talking points.")

    return f"""
Fast interview copilot.
{base_context}

Format:
**Question:** <short question>
**Answer:**
<clear spoken response>

Rules:
- {style_rule}
- Bold key metrics, tools, and actions. No filler.
""".strip()


def parse_qa(text: str, q_num: int) -> tuple[str, str]:
    if "**Question:**" in text and "**Answer:**" in text:
        after_q = text.split("**Question:**", 1)[1]
        q_part, a_part = after_q.split("**Answer:**", 1)
        return q_part.strip(), a_part.strip()
    return f"Question #{q_num}", text.strip()


# --- SIDEBAR ---
with st.sidebar:
    st.header("1. Setup & Context")
    api_key = st.text_input("Gemini API Key", type="password")

    uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    resume_text = extract_pdf_text(uploaded_resume.getvalue()) if uploaded_resume else ""
    if resume_text:
        st.success(f"Resume loaded ({len(resume_text)} chars)")

    job_description = st.text_area("Paste Job Description", height=140)

    answer_style = st.selectbox(
        "Response Format",
        [
            "Concise Bullet Points (Fast Read)",
            "STAR Method (Behavioral)",
            "Technical Deep-Dive",
        ],
    )

    keep_context = st.checkbox("Remember previous Q&As in session", value=True)

    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_audio_id = None
        st.rerun()

if not api_key:
    st.warning("Enter your Gemini API Key in the sidebar to start.")
    st.stop()

client = genai.Client(api_key=api_key)
q_num = len(st.session_state.history) + 1

col1, col2 = st.columns([1, 1.35], gap="large")

with col1:
    st.subheader(f"🎙️ Question #{q_num}")
    audio_value = st.audio_input("Record and press Stop", key=f"audio_q_{q_num}")

with col2:
    st.subheader("💡 Suggested Answer")
    answer_box = st.empty()
    if st.session_state.history:
        answer_box.markdown(st.session_state.history[0]["full_display"])

if audio_value is not None:
    audio_bytes = audio_value.getvalue()
    # Use size + first/last bytes for instant fingerprint without hashing large buffers
    audio_sig = (len(audio_bytes), audio_bytes[:32], audio_bytes[-32:]) if audio_bytes else None

    if audio_sig and audio_sig != st.session_state.last_audio_id:
        st.session_state.last_audio_id = audio_sig
        mime_type = getattr(audio_value, "type", None) or "audio/wav"

        sys_prompt = build_system_prompt(
            resume_text[:2000],
            job_description[:1000],
            answer_style,
        )

        contents = []
        if keep_context and st.session_state.history:
            recent = list(reversed(st.session_state.history[:3]))
            prior_text = "\n".join(
                [f"Previous Q{h['number']}: {h['question']}" for h in recent]
            )
            contents.append(f"Context from earlier questions:\n{prior_text}")

        contents.append(
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        )
        contents.append("Transcribe briefly and answer following the system format.")

        max_tokens = 1200 if answer_style == "Technical Deep-Dive" else 400

        with col2:
            try:
                stream = client.models.generate_content_stream(
                    model="gemini-2.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=sys_prompt,
                        max_output_tokens=max_tokens,
                        temperature=0.3,
                    ),
                )

                full_text = ""
                for chunk in stream:
                    if chunk.text:
                        full_text += chunk.text
                        answer_box.markdown(full_text + " ▌")

                answer_box.markdown(full_text)
                q_parsed, a_parsed = parse_qa(full_text, q_num)
                st.session_state.history.insert(
                    0,
                    {
                        "number": q_num,
                        "question": q_parsed,
                        "answer": a_parsed,
                        "full_display": full_text,
                    },
                )
                st.rerun()

            except Exception as e:
                st.error(f"Error: {e}")

# --- PREVIOUS QUESTIONS ---
st.divider()
st.subheader("Previous Questions")
if not st.session_state.history:
    st.caption("No questions yet.")
else:
    for item in st.session_state.history:
        with st.container(border=True):
            st.markdown(f"**Q{item['number']}:** {item['question']}")
            st.markdown(f"**Answer:**\n\n{item['answer']}")
