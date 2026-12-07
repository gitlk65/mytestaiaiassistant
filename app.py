import base64
import hashlib
import io
import wave
import numpy as np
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
- **Point 1:** <Thorough, natural, easy-to-read explanation covering core concept and mechanics>
- **Point 2:** <Thorough, natural, easy-to-read explanation covering architecture, execution flow, or internals>
- **Point 3:** <Thorough, natural, easy-to-read explanation covering practical implementation details>
- **Point 4:** <Thorough, natural, easy-to-read explanation covering trade-offs, bottlenecks, or edge cases>
- **Point 5:** <Thorough, natural, easy-to-read explanation covering scaling, reliability, or best practices>

### Code, Syntax & Example
<Clean syntax/code block plus a concrete input -> output or real-world example>

Rules for Technical Deep-Dive:
- Do NOT include a Short Bullet Points section.
- Start directly with **Spoken Elaboration (Point-by-Point)** providing **5 well-elaborated bullet points** (`- **Point 1:** ...` through `- **Point 5:** ...`), each clearly explained in natural, readable prose.
- It does NOT need to use first-person ("I"); write in natural, clear, readable form.
- End with **Code, Syntax & Example** containing a well-formatted fenced code block and a concrete example.
- Bold key terms, functions, and metrics for fast scanning.
- Keep responses clear, practical, and free of introductory filler; build on prior session turns when relevant.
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
            "max_output_tokens": 2800,
        }
    return {
        "thinking_level": "minimal",
        "max_output_tokens": 800,
    }


def optimize_wav_for_speech(raw_bytes: bytes) -> tuple[bytes, str]:
    """Convert WAV to 16 kHz mono 16-bit PCM to speed up upload; fallback to original."""
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if channels == 1 and sample_width == 2 and sample_rate == 16000:
            return raw_bytes, "audio/wav"

        if sample_width == 2 and channels >= 1 and sample_rate > 0:
            samples = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
            if sample_rate != 16000 and len(samples) > 0:
                target_len = max(1, int(round(len(samples) * 16000 / sample_rate)))
                old_idx = np.linspace(0, len(samples) - 1, num=len(samples))
                new_idx = np.linspace(0, len(samples) - 1, num=target_len)
                samples = np.interp(new_idx, old_idx, samples).astype(np.int16)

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
        reader = PdfReader(uploaded_resume)
        resume_text = "\n".join(
            [page.extract_text() for page in reader.pages if page.extract_text()]
        )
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

client = genai.Client(api_key=api_key)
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


def looks_incomplete(text: str, style: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if style == "Technical Deep-Dive":
        has_code_section = "Code, Syntax & Example" in stripped
        open_fence_count = stripped.count("```") % 2
        return (not has_code_section) or (open_fence_count != 0)
    return False


if audio_value is not None:
    raw_bytes = audio_value.getvalue()
    audio_hash = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None

    if audio_hash and audio_hash != st.session_state.last_processed_hash:
        st.session_state.last_processed_hash = audio_hash
        with col2:
            full_response = ""
            captured_id = None
            try:
                answer_container.markdown("_Streaming answer..._")
                opt_bytes, mime = optimize_wav_for_speech(raw_bytes)
                audio_b64 = base64.b64encode(opt_bytes).decode("utf-8")

                resume_cap = 3500 if answer_style == "Technical Deep-Dive" else 2500
                jd_cap = 1800 if answer_style == "Technical Deep-Dive" else 1200

                sys_prompt = build_cached_system_prompt(
                    resume_text[:resume_cap],
                    job_description[:jd_cap],
                    answer_style,
                )

                prompt_instruction = (
                    f"Q{q_num}: Transcribe briefly, then output Spoken Elaboration (Point-by-Point) "
                    "with 5 well-elaborated points in natural readable form (no Short Bullet Points, no first-person requirement), "
                    "followed by Code, Syntax & Example."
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

                if full_response.strip():
                    if full_response.count("```") % 2 != 0:
                        full_response += "\n```"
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
                    if looks_incomplete(full_response, answer_style):
                        st.session_state.last_processed_hash = None
                    st.rerun()
                else:
                    st.session_state.last_processed_hash = None
                    st.warning("⚠️ No text returned from stream. Please stop and record again.")

            except Exception as e:
                st.session_state.last_processed_hash = None
                if full_response.strip():
                    if full_response.count("```") % 2 != 0:
                        full_response += "\n```"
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
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    st.warning("⏳ Rate limit reached. Wait 20–30 seconds and record again.")
                elif "API_KEY_INVALID" in err or "403" in err or "expired" in err.lower():
                    st.error("🔑 API key invalid or expired. Paste a new key in the sidebar.")
                else:
                    st.error(f"Stream interrupted ({e}). Partial text was kept if available.")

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
