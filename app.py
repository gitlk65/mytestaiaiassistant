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
if "genai_client" not in st.session_state:
    st.session_state.genai_client = None
if "genai_api_key" not in st.session_state:
    st.session_state.genai_api_key = None


@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(
        [page.extract_text() for page in reader.pages if page.extract_text()]
    )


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
- **Point 1:** <Clear, well-elaborated explanation in natural readable form>
- **Point 2:** <Clear, well-elaborated explanation in natural readable form>
- **Point 3:** <Clear, well-elaborated explanation in natural readable form>
- **Point 4:** <Clear, well-elaborated explanation in natural readable form>
- **Point 5:** <Clear, well-elaborated explanation in natural readable form>

### Code, Syntax & Example
<Clean syntax/code block plus a concrete input -> output or real-world example>

Rules for Technical Deep-Dive:
- Do NOT include a Short Bullet Points section.
- Output **Spoken Elaboration (Point-by-Point)** with **5 points** (`- **Point 1:**` through `- **Point 5:**`), each on its own line with a thorough, natural, easy-to-read explanation.
- Do NOT force first-person ("I") phrasing; write in natural, clear, readable form suitable for quick reading and speaking.
- End with **Code, Syntax & Example** containing a well-formatted fenced code block and a concrete example.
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
            "max_output_tokens": 1300,
        }
    return {
        "thinking_level": "minimal",
        "max_output_tokens": 420,
    }


def optimize_wav_for_speech(raw_bytes: bytes) -> tuple[bytes, str]:
    """Fast path for WAV audio; downsample to 16 kHz mono 16-bit PCM only when larger/needed."""
    # If already small (e.g., < 250 KB), upload directly to save CPU resampling time.
    if len(raw_bytes) < 250_000:
        return raw_bytes, "audio/wav"

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if channels == 1 and sample_width == 2 and sample_rate == 16000:
            return raw_bytes, "audio/wav"

        if sample_width == 2 and channels >= 1 and sample_rate > 0:
            import numpy as np

            samples = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
            if sample_rate != 16000 and len(samples) > 0:
                step = sample_rate / 16000.0
                idx = np.arange(0, len(samples), step)
                idx = idx[idx < len(samples)].astype(np.int32)
                samples = samples[idx]

            out_buf = io.BytesIO()
            with wave.open(out_buf, "wb") as out_wf:
                out_wf.setnchannels(1)
                out_wf.setsampwidth(2)
                out_wf.setframerate(16000)
                out_wf.writeframes(samples.tobytes())
            return out_buf.getvalue(), "audio/wav"
    except Exception:
        pass
    return raw_bytes, "audio/wav"


# --- SIDEBAR: Configuration & Context ---
with st.sidebar:
    st.header("1. Setup & Context")
    api_key = st.text_input("Gemini API Key", type="password", help="Get one from Google AI Studio")

    uploaded_resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    resume_text = ""
    if uploaded_resume:
        resume_text = extract_pdf_text(uploaded_resume.getvalue())
        st.success(f"Resume loaded ({len(resume_text)} chars)")

    job_description = st.text_area(
        "Paste Job Description",
        height=160,
        placeholder="Paste the target role's responsibilities and requirements here...",
    )

    answer_style = st.selectbox(
        "Response Format",
        [
            "Concise Bullet Points (Fast Read)",
            "STAR Method (Behavioral)",
            "Technical Deep-Dive",
        ],
    )

    keep_context = st.checkbox(
        "Remember previous Q&As in session",
        value=True,
        help="Keeps Q1–Q3 context for follow-ups and avoids repeating examples.",
    )

    if st.button("🔄 Reset Interview Session", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_interaction_id = None
        st.session_state.last_processed_hash = None
        st.rerun()

# --- MAIN AREA: Live Assistant ---
if not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar to activate the assistant.")
    st.stop()

if st.session_state.genai_client is None or st.session_state.genai_api_key != api_key:
    st.session_state.genai_client = genai.Client(api_key=api_key)
    st.session_state.genai_api_key = api_key

client = st.session_state.genai_client
q_num = len(st.session_state.history) + 1

col1, col2 = st.columns([1, 1.3], gap="large")

with col1:
    st.subheader(f"🎙️ Record Question #{q_num}")
    st.markdown("Start recording, then **stop** right when the question finishes.")
    audio_value = st.audio_input(
        f"Record Question #{q_num}",
        key=f"audio_q_{q_num}",
    )

with col2:
    st.subheader("💡 Live Question & Suggested Answer")
    answer_container = st.empty()
    if st.session_state.history:
        answer_container.markdown(st.session_state.history[0]["full_display"])


def extract_interaction_id(event) -> str | None:
    if getattr(event, "interaction_id", None):
        return event.interaction_id
    interaction_obj = getattr(event, "interaction", None)
    if interaction_obj and getattr(interaction_obj, "id", None):
        return interaction_obj.id
    return None


def parse_qa(text: str) -> tuple[str, str]:
    q_marker = "**Question:**"
    a_marker = "**Answer:**"
    if q_marker in text and a_marker in text:
        after_q = text.split(q_marker, 1)[1]
        q_part, a_part = after_q.split(a_marker, 1)
        return q_part.strip(), a_part.strip()
    return f"Audio Question #{q_num}", text.strip()


if audio_value is not None:
    raw_bytes = audio_value.getvalue()
    audio_hash = hashlib.sha256(raw_bytes).hexdigest()

    if raw_bytes and audio_hash != st.session_state.last_processed_hash:
        st.session_state.last_processed_hash = audio_hash
        with col2:
            try:
                opt_bytes, mime = optimize_wav_for_speech(raw_bytes)
                audio_b64 = base64.b64encode(opt_bytes).decode("utf-8")

                resume_cap = 2500 if answer_style == "Technical Deep-Dive" else 1800
                jd_cap = 1200 if answer_style == "Technical Deep-Dive" else 900

                sys_prompt = build_cached_system_prompt(
                    resume_text[:resume_cap],
                    job_description[:jd_cap],
                    answer_style,
                )

                prompt_instruction = (
                    f"Q{q_num}: Transcribe briefly, then output Spoken Elaboration (Point-by-Point) "
                    "as 5 detailed, natural readable bullet points (- **Point 1:** through - **Point 5:**) "
                    "without forcing first-person phrasing, followed by Code, Syntax & Example."
                    if answer_style == "Technical Deep-Dive"
                    else f"Q{q_num}: Transcribe briefly and answer."
                )

                prompt_input = [
                    {
                        "type": "text",
                        "text": prompt_instruction,
                    },
                    {
                        "type": "audio",
                        "data": audio_b64,
                        "mime_type": mime,
                    },
                ]

                create_kwargs = {
                    "model": "gemini-3.5-flash-lite",
                    "input": prompt_input,
                    "system_instruction": sys_prompt,
                    "generation_config": get_generation_config(answer_style),
                    "stream": True,
                }
                if keep_context and st.session_state.last_interaction_id:
                    create_kwargs["previous_interaction_id"] = (
                        st.session_state.last_interaction_id
                    )

                stream = client.interactions.create(**create_kwargs)

                full_response = ""
                captured_id = None
                for event in stream:
                    ev_id = extract_interaction_id(event)
                    if ev_id:
                        captured_id = ev_id
                    if (
                        getattr(event, "event_type", None) == "step.delta"
                        and getattr(event.delta, "type", None) == "text"
                        and event.delta.text
                    ):
                        full_response += event.delta.text
                        answer_container.markdown(full_response + "▌")

                answer_container.markdown(full_response)

                if captured_id:
                    st.session_state.last_interaction_id = captured_id

                parsed_q, parsed_a = parse_qa(full_response)
                st.session_state.history.insert(
                    0,
                    {
                        "number": q_num,
                        "question": parsed_q,
                        "answer": parsed_a,
                        "full_display": full_response,
                    },
                )
                st.rerun()

            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    st.warning("⏳ Rate limit reached. Wait 20–30 seconds and record again.")
                elif "API_KEY_INVALID" in err or "403" in err or "expired" in err.lower():
                    st.error("🔑 API key invalid or expired. Paste a new key in the sidebar.")
                else:
                    st.error(f"Error generating response: {e}")

# --- PREVIOUS QUESTIONS SECTION ---
st.divider()
st.subheader("Previous Questions in This Session")

if not st.session_state.history:
    st.caption("No questions asked yet. Record and stop to generate your first question and answer.")
else:
    for item in st.session_state.history:
        with st.container(border=True):
            st.markdown(f"**Q{item['number']}:** {item['question']}")
            st.markdown(f"**Answer:**\n\n{item['answer']}")
