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
st.caption("Click record, ask the question, and stop recording—the answer streams immediately.")

# --- SESSION STATE ---
if "history" not in st.session_state:
    st.session_state.history = []
if "last_interaction_id" not in st.session_state:
    st.session_state.last_interaction_id = None
if "last_processed_hash" not in st.session_state:
    st.session_state.last_processed_hash = None
if "active_q_num" not in st.session_state:
    st.session_state.active_q_num = 1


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
- <Short spoken point 1 (max 12 words)>
- <Short spoken point 2 (max 12 words)>
- <Short spoken point 3 (max 12 words)>
- <Short spoken point 4 (max 12 words)>

### Spoken Elaboration (Point-by-Point)
- **Point 1:** <Natural, easy-to-say-aloud spoken point explaining core mechanism/concept in 1–2 sentences.>
- **Point 2:** <Natural spoken point covering key detail, edge case, or trade-off in 1–2 sentences.>
- **Point 3:** <Natural spoken point tying into practical usage or performance.>

### Code, Syntax & Example
<Provide clean, well-commented sample code/syntax and a concrete input -> output example tailored directly to the question asked.>

Rules for Technical Deep-Dive:
- Output **Short Bullet Points** FIRST so the candidate can glance and speak right away.
- Below that, give **Spoken Elaboration (Point-by-Point)** written in clear, conversational, easy-to-speak phrasing (no dense blocks of prose).
- Below that, provide **Code, Syntax & Example** tailored to the exact question asked.
- Bold key terms, metrics, and functions for rapid scanning.
- Zero filler text before **Question:**.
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
            "max_output_tokens": 1400,
        }
    return {
        "thinking_level": "minimal",
        "max_output_tokens": 450,
    }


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
        st.session_state.active_q_num = 1
        st.rerun()

# --- MAIN AREA: Live Assistant ---
if not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar to activate the assistant.")
    st.stop()

client = genai.Client(api_key=api_key)
q_num = st.session_state.active_q_num

col1, col2 = st.columns([1, 1.3], gap="large")

with col1:
    st.subheader(f"🎙️ Record Question #{q_num}")
    st.markdown("Click record, ask the question, and click **Stop**.")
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


def parse_qa(text: str, current_q: int) -> tuple[str, str]:
    q_marker = "**Question:**"
    a_marker = "**Answer:**"
    if q_marker in text and a_marker in text:
        after_q = text.split(q_marker, 1)[1]
        q_part, a_part = after_q.split(a_marker, 1)
        return q_part.strip(), a_part.strip()
    return f"Audio Question #{current_q}", text.strip()


history_placeholder = st.empty()


def render_history():
    with history_placeholder.container():
        st.divider()
        st.subheader("Previous Questions in This Session")
        if not st.session_state.history:
            st.caption("No questions asked yet. Record and stop to generate your first question and answer.")
        else:
            for item in st.session_state.history:
                with st.container(border=True):
                    st.markdown(f"**Q{item['number']}:** {item['question']}")
                    st.markdown(f"**Answer:**\n\n{item['answer']}")


if audio_value is not None:
    raw_bytes = audio_value.getvalue()
    audio_hash = hashlib.sha256(raw_bytes).hexdigest()

    if raw_bytes and audio_hash != st.session_state.last_processed_hash:
        st.session_state.last_processed_hash = audio_hash
        with col2:
            try:
                audio_b64 = base64.b64encode(raw_bytes).decode("utf-8")

                resume_cap = 3500 if answer_style == "Technical Deep-Dive" else 2500
                jd_cap = 1800 if answer_style == "Technical Deep-Dive" else 1200

                sys_prompt = build_cached_system_prompt(
                    resume_text[:resume_cap],
                    job_description[:jd_cap],
                    answer_style,
                )

                prompt_instruction = (
                    f"Q{q_num}: Transcribe briefly, then give Short Bullet Points first, "
                    "then point-by-point easy-to-speak elaboration, then sample code/syntax and an example."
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
                        "mime_type": "audio/wav",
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

                parsed_q, parsed_a = parse_qa(full_response, q_num)
                st.session_state.history.insert(
                    0,
                    {
                        "number": q_num,
                        "question": parsed_q,
                        "answer": parsed_a,
                        "full_display": full_response,
                    },
                )
                # Increment active question counter for the next recording without blocking the rendered stream
                st.session_state.active_q_num = q_num + 1

            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    st.warning("⏳ Rate limit reached. Wait 20–30 seconds and record again.")
                elif "API_KEY_INVALID" in err or "403" in err or "expired" in err.lower():
                    st.error("🔑 API key invalid or expired. Paste a new key in the sidebar.")
                else:
                    st.error(f"Error generating response: {e}")

render_history()
