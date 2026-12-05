
import base64
import hashlib
import io
import wave

import streamlit as st
from google import genai
from pypdf import PdfReader


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Interview Copilot Prototype",
    page_icon="🦜",
    layout="wide",
)

st.title("🦜 Real-Time AI Interview Assistant")

st.caption(
    "Record your interview question, click Stop, "
    "and your AI-generated answer appears automatically."
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "history": [],
    "last_interaction_id": None,
    "last_processed_hash": None,
    "processing_hash": None,
    "audio_widget_version": 0,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SYSTEM PROMPT
# ============================================================

@st.cache_data(show_spinner=False)
def build_cached_system_prompt(
    resume_snippet: str,
    jd_snippet: str,
    style: str,
) -> str:

    base_context = (
        f"Candidate Resume:\n"
        f"{resume_snippet or 'General technical/professional background.'}\n\n"
        f"Target Role / JD:\n"
        f"{jd_snippet or 'General engineering/technical role.'}"
    )

    if style == "Technical Deep-Dive":

        return f"""
You are a real-time technical interview copilot.

{base_context}

Your responsibility is to help the candidate answer interview
questions naturally, confidently, and technically accurately.

OUTPUT FORMAT:

**Question:** <Transcribed interview question>

**Answer:**

### Short Bullet Points

- <Point 1: concise first-person spoken answer>
- <Point 2: concise spoken answer>
- <Point 3: concise spoken answer>
- <Point 4: concise spoken answer>
- <Point 5: concise spoken answer>

### Spoken Elaboration (Point-by-Point)

- **Point 1:** <Natural spoken explanation>
- **Point 2:** <Natural spoken explanation>
- **Point 3:** <Natural spoken explanation>

### Code, Syntax & Example

<Provide relevant syntax, code, and a practical example.>

RULES:

1. ALWAYS generate exactly FIVE short bullet points FIRST.
2. Each bullet should contain a maximum of 15 words.
3. Use first-person language where appropriate.
4. Make the first five bullets immediately speakable.
5. Provide exactly THREE elaboration bullet points.
6. Include practical code only when relevant to the question.
7. Include a concrete input/output or real-world example.
8. Bold important technical terms, functions, and metrics.
9. Avoid unnecessary introductory explanations.
10. Use the resume and job description when relevant.
11. Maintain continuity with previous interview questions.
12. Never invent the candidate's experience or achievements.
""".strip()

    style_rule = {
        "Concise Bullet Points (Fast Read)": (
            "Provide 3–5 short, scannable bullets, "
            "with a maximum of 14 words each."
        ),
        "STAR Method (Behavioral)": (
            "Use crisp Situation, Task, Action, and Result sections."
        ),
    }.get(
        style,
        "Provide concise, natural, spoken talking points."
    )

    return f"""
You are a fast real-time AI interview copilot.

{base_context}

OUTPUT FORMAT:

**Question:** <Short transcribed question>

**Answer:**
<First-person natural spoken response>

RULES:

1. {style_rule}
2. Use first-person language.
3. Bold important metrics, tools, and action verbs.
4. Build on previous interview answers when relevant.
5. Avoid repeating previous examples unnecessarily.
6. Do not invent candidate experience.
7. Avoid unnecessary introductory filler.
""".strip()


# ============================================================
# GENERATION CONFIGURATION
# ============================================================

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


# ============================================================
# AUDIO OPTIMIZATION
# ============================================================

def optimize_wav_for_speech(raw_bytes: bytes) -> tuple[bytes, str]:
    """
    Convert WAV audio to 16 kHz mono 16-bit PCM.
    If conversion fails, use the original audio.
    """

    try:

        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:

            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if (
            channels == 1
            and sample_width == 2
            and sample_rate == 16000
        ):
            return raw_bytes, "audio/wav"

        if sample_width == 2 and channels >= 1 and sample_rate > 0:

            import numpy as np

            samples = np.frombuffer(
                frames,
                dtype=np.int16,
            )

            if channels > 1:

                samples = samples.reshape(
                    -1,
                    channels,
                ).mean(axis=1).astype(np.int16)

            if sample_rate != 16000 and len(samples) > 0:

                target_len = max(
                    1,
                    int(round(len(samples) * 16000 / sample_rate)),
                )

                old_idx = np.linspace(
                    0,
                    len(samples) - 1,
                    num=len(samples),
                )

                new_idx = np.linspace(
                    0,
                    len(samples) - 1,
                    num=target_len,
                )

                samples = np.interp(
                    new_idx,
                    old_idx,
                    samples,
                ).astype(np.int16)

            output_buffer = io.BytesIO()

            with wave.open(output_buffer, "wb") as out_wf:

                out_wf.setnchannels(1)
                out_wf.setsampwidth(2)
                out_wf.setframerate(16000)

                out_wf.writeframes(samples.tobytes())

            return output_buffer.getvalue(), "audio/wav"

    except Exception:
        pass

    return raw_bytes, "audio/wav"


# ============================================================
# INTERACTION ID EXTRACTION
# ============================================================

def extract_interaction_id(event) -> str | None:

    if getattr(event, "interaction_id", None):
        return event.interaction_id

    interaction_obj = getattr(
        event,
        "interaction",
        None,
    )

    if interaction_obj and getattr(interaction_obj, "id", None):
        return interaction_obj.id

    return None


# ============================================================
# QUESTION AND ANSWER PARSING
# ============================================================

def parse_qa(text: str, question_number: int) -> tuple[str, str]:

    q_marker = "**Question:**"
    a_marker = "**Answer:**"

    if q_marker in text and a_marker in text:

        after_q = text.split(q_marker, 1)[1]

        q_part, a_part = after_q.split(
            a_marker,
            1,
        )

        return q_part.strip(), a_part.strip()

    return (
        f"Audio Question #{question_number}",
        text.strip(),
    )


# ============================================================
# SIDEBAR: CONFIGURATION AND CONTEXT
# ============================================================

with st.sidebar:

    st.header("1. Setup & Context")

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Get your API key from Google AI Studio.",
    )

    st.divider()

    st.subheader("📄 Candidate Resume")

    uploaded_resume = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
    )

    resume_text = ""

    if uploaded_resume:

        try:

            reader = PdfReader(uploaded_resume)

            resume_text = "\n".join(
                [
                    page.extract_text() or ""
                    for page in reader.pages
                ]
            )

            st.success(
                f"Resume loaded ({len(resume_text)} characters)"
            )

        except Exception as e:

            st.error(f"Unable to read PDF: {e}")

    st.divider()

    st.subheader("💼 Target Job Description")

    job_description = st.text_area(
        "Paste Job Description",
        height=160,
        placeholder=(
            "Paste the target role's responsibilities "
            "and requirements here..."
        ),
    )

    st.divider()

    st.subheader("⚙️ Answer Configuration")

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
        help=(
            "Uses previous interview interactions "
            "to maintain conversation context."
        ),
    )

    st.divider()

    if st.button(
        "🔄 Reset Interview Session",
        use_container_width=True,
    ):

        st.session_state.history = []
        st.session_state.last_interaction_id = None
        st.session_state.last_processed_hash = None
        st.session_state.processing_hash = None

        # Generate a new audio widget key
        st.session_state.audio_widget_version += 1

        st.rerun()


# ============================================================
# API KEY VALIDATION
# ============================================================

if not api_key:

    st.warning(
        "🔑 Please enter your Gemini API Key in the sidebar "
        "to activate the assistant."
    )

    st.stop()


# ============================================================
# GEMINI CLIENT
# ============================================================

client = genai.Client(
    api_key=api_key,
)


# ============================================================
# QUESTION NUMBER
# ============================================================

q_num = len(st.session_state.history) + 1


# ============================================================
# MAIN INTERFACE
# ============================================================

col1, col2 = st.columns(
    [1, 1.3],
    gap="large",
)


# ============================================================
# LEFT COLUMN: AUDIO RECORDING
# ============================================================

with col1:

    st.subheader(
        f"🎙️ Record Question #{q_num}"
    )

    st.markdown(
        """
        1. Click **Start Recording**.
        2. Ask your interview question.
        3. Click **Stop Recording**.
        4. Your AI answer generates automatically.
        """
    )

    audio_widget_key = (
        f"audio_q_{q_num}_"
        f"{st.session_state.audio_widget_version}"
    )

    audio_value = st.audio_input(
        f"Record Question #{q_num}",
        key=audio_widget_key,
    )

    st.caption(
        "⚡ No Generate Answer button required."
    )


# ============================================================
# RIGHT COLUMN: ANSWER DISPLAY
# ============================================================

with col2:

    st.subheader(
        "💡 Live Question & Suggested Answer"
    )

    answer_container = st.empty()

    if st.session_state.history:

        answer_container.markdown(
            st.session_state.history[0]["full_display"]
        )

    else:

        answer_container.info(
            "Your generated interview answer will appear here "
            "automatically after you stop recording."
        )


# ============================================================
# AUTOMATIC AUDIO PROCESSING
# TRIGGERED WHEN STOP RECORDING IS CLICKED
# ============================================================

if audio_value is not None:

    raw_bytes = audio_value.getvalue()

    if raw_bytes:

        audio_hash = hashlib.sha256(
            raw_bytes
        ).hexdigest()

        # Prevent duplicate submissions
        already_processed = (
            audio_hash == st.session_state.last_processed_hash
        )

        currently_processing = (
            audio_hash == st.session_state.processing_hash
        )

        if not already_processed and not currently_processing:

            # Mark audio as processing
            st.session_state.processing_hash = audio_hash

            with col2:

                answer_container.empty()

                status_box = st.status(
                    "🎧 Recording received. Starting AI analysis...",
                    expanded=True,
                )

                try:

                    # ------------------------------------------------
                    # STEP 1: PREPARE AUDIO
                    # ------------------------------------------------

                    status_box.write(
                        "🎵 Preparing recorded audio..."
                    )

                    opt_bytes, mime = optimize_wav_for_speech(
                        raw_bytes
                    )

                    audio_b64 = base64.b64encode(
                        opt_bytes
                    ).decode("utf-8")

                    # ------------------------------------------------
                    # STEP 2: PREPARE CANDIDATE CONTEXT
                    # ------------------------------------------------

                    resume_cap = (
                        3500
                        if answer_style == "Technical Deep-Dive"
                        else 2500
                    )

                    jd_cap = (
                        1800
                        if answer_style == "Technical Deep-Dive"
                        else 1200
                    )

                    sys_prompt = build_cached_system_prompt(
                        resume_text[:resume_cap],
                        job_description[:jd_cap],
                        answer_style,
                    )

                    # ------------------------------------------------
                    # STEP 3: PREPARE PROMPT
                    # ------------------------------------------------

                    if answer_style == "Technical Deep-Dive":

                        prompt_instruction = f"""
Q{q_num}: Listen to the complete audio recording.

Immediately transcribe the interview question and
generate the answer in the requested format.

PRIORITY:
- Start with exactly FIVE short bullet points.
- Make the bullets concise and immediately speakable.
- Follow with THREE spoken elaboration points.
- Finish with relevant code, syntax and a practical example.
- Avoid unnecessary introductions.
"""

                    else:

                        prompt_instruction = f"""
Q{q_num}: Listen to the complete audio recording.

Briefly transcribe the interview question and immediately
generate a natural, concise, first-person spoken answer.

Follow the selected response format.
Avoid unnecessary introductions.
"""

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

                    # ------------------------------------------------
                    # STEP 4: SEND REQUEST TO GEMINI
                    # ------------------------------------------------

                    status_box.write(
                        "🚀 Sending audio to Gemini..."
                    )

                    create_kwargs = {

                        "model": "gemini-3.5-flash-lite",

                        "input": prompt_input,

                        "system_instruction": sys_prompt,

                        "generation_config": get_generation_config(
                            answer_style
                        ),

                        "stream": True,

                    }

                    # Maintain previous interaction context
                    if (
                        keep_context
                        and st.session_state.last_interaction_id
                    ):

                        create_kwargs[
                            "previous_interaction_id"
                        ] = st.session_state.last_interaction_id

                    # Start Gemini streaming
                    stream = client.interactions.create(
                        **create_kwargs
                    )

                    # ------------------------------------------------
                    # STEP 5: STREAM ANSWER LIVE
                    # ------------------------------------------------

                    status_box.write(
                        "⚡ Generating your interview answer..."
                    )

                    full_response = ""

                    captured_id = None

                    first_token_received = False

                    for event in stream:

                        # Extract interaction ID
                        ev_id = extract_interaction_id(event)

                        if ev_id:

                            captured_id = ev_id

                        # Capture text streaming events
                        if (
                            getattr(event, "event_type", None)
                            == "step.delta"
                            and getattr(
                                getattr(event, "delta", None),
                                "type",
                                None,
                            ) == "text"
                        ):

                            token = event.delta.text

                            if token:

                                full_response += token

                                if not first_token_received:

                                    first_token_received = True

                                    status_box.write(
                                        "✅ First response received. "
                                        "Displaying answer..."
                                    )

                                # Update answer immediately
                                answer_container.markdown(
                                    full_response + " ▌"
                                )

                    # ------------------------------------------------
                    # STEP 6: DISPLAY COMPLETE ANSWER
                    # ------------------------------------------------

                    if not full_response.strip():

                        raise ValueError(
                            "Gemini returned an empty response. "
                            "Please try recording again."
                        )

                    answer_container.markdown(
                        full_response
                    )

                    # ------------------------------------------------
                    # STEP 7: SAVE INTERACTION ID
                    # ------------------------------------------------

                    if captured_id:

                        st.session_state.last_interaction_id = (
                            captured_id
                        )

                    # ------------------------------------------------
                    # STEP 8: SAVE QUESTION AND ANSWER
                    # ------------------------------------------------

                    parsed_q, parsed_a = parse_qa(
                        full_response,
                        q_num,
                    )

                    st.session_state.history.insert(
                        0,
                        {
                            "number": q_num,
                            "question": parsed_q,
                            "answer": parsed_a,
                            "full_display": full_response,
                        },
                    )

                    # Mark successfully processed audio
                    st.session_state.last_processed_hash = (
                        audio_hash
                    )

                    st.session_state.processing_hash = None

                    status_box.update(
                        label="✅ Answer generated successfully!",
                        state="complete",
                        expanded=False,
                    )

                    # Refresh application for next question
                    st.rerun()

                # ----------------------------------------------------
                # ERROR HANDLING
                # ----------------------------------------------------

                except Exception as e:

                    st.session_state.processing_hash = None

                    err = str(e)

                    if (
                        "429" in err
                        or "RESOURCE_EXHAUSTED" in err
                    ):

                        st.error(
                            "⏳ Gemini rate limit reached. "
                            "Please wait 20–30 seconds and try again."
                        )

                    elif (
                        "API_KEY_INVALID" in err
                        or "403" in err
                        or "expired" in err.lower()
                    ):

                        st.error(
                            "🔑 Gemini API key is invalid or expired. "
                            "Please enter a valid API key."
                        )

                    else:

                        st.error(
                            f"❌ Error generating response: {err}"
                        )


# ============================================================
# PREVIOUS QUESTIONS SECTION
# ============================================================

st.divider()

st.subheader(
    "📚 Previous Questions in This Session"
)

if not st.session_state.history:

    st.caption(
        "No questions asked yet. "
        "Record and stop to generate your first answer."
    )

else:

    for item in st.session_state.history:

        with st.container(border=True):

            st.markdown(
                f"**Q{item['number']}:** {item['question']}"
            )

            st.markdown(
                f"**Answer:**\n\n{item['answer']}"
            )
