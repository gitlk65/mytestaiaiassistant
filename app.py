import asyncio
import base64
import io
import json
import threading
import queue
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pypdf import PdfReader

st.set_page_config(
    page_title="Interview Copilot Prototype",
    page_icon="🦜",
    layout="wide",
)

st.title("🦜 Real-Time AI Interview Assistant (Zero-Latency Live Stream)")
st.caption("Audio streams live to Gemini as you speak—pressing Stop triggers an immediate answer.")

# --- SESSION STATE ---
if "history" not in st.session_state:
    st.session_state.history = []
if "live_transcript_and_answer" not in st.session_state:
    st.session_state.live_transcript_and_answer = ""


@st.cache_data(show_spinner=False)
def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(
        [page.extract_text() for page in reader.pages if page.extract_text()]
    )


@st.cache_data(show_spinner=False)
def build_cached_system_prompt(
    resume_snippet: str,
    jd_snippet: str,
    style: str,
    prior_summary: str,
) -> str:
    base_context = (
        f"Candidate Resume:\n{resume_snippet or 'General technical/professional background.'}\n\n"
        f"Target Role / JD:\n{jd_snippet or 'General engineering/technical role.'}"
    )
    if prior_summary:
        base_context += f"\n\nPrior Session Q&As (avoid repeating examples):\n{prior_summary}"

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
- Keep responses practical and free of introductory filler.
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
- No filler text.
""".strip()


def format_prior_context(history: list[dict], keep_context: bool) -> str:
    if not keep_context or not history:
        return ""
    recent = list(reversed(history[:3]))
    return "\n".join([f"Q{item['number']}: {item['question']}" for item in recent])


def parse_qa(text: str, q_num: int) -> tuple[str, str]:
    q_marker = "**Question:**"
    a_marker = "**Answer:**"
    if q_marker in text and a_marker in text:
        after_q = text.split(q_marker, 1)[1]
        q_part, a_part = after_q.split(a_marker, 1)
        return q_part.strip(), a_part.strip()
    return f"Audio Question #{q_num}", text.strip()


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
        st.session_state.live_transcript_and_answer = ""
        st.rerun()

# --- MAIN AREA: Live Assistant ---
if not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar to activate the assistant.")
    st.stop()

q_num = len(st.session_state.history) + 1

resume_cap = 2500 if answer_style == "Technical Deep-Dive" else 1800
jd_cap = 1200 if answer_style == "Technical Deep-Dive" else 900
prior_summary = format_prior_context(st.session_state.history, keep_context)

sys_prompt = build_cached_system_prompt(
    resume_text[:resume_cap],
    job_description[:jd_cap],
    answer_style,
    prior_summary,
)

prompt_instruction = (
    f"Q{q_num}: Transcribe briefly, then output Spoken Elaboration (Point-by-Point) "
    "as 5 detailed, natural readable bullet points (- **Point 1:** through - **Point 5:**) "
    "without forcing first-person phrasing, followed by Code, Syntax & Example."
    if answer_style == "Technical Deep-Dive"
    else f"Q{q_num}: Transcribe briefly and answer."
)

# Browser-direct Gemini Multimodal Live WebSocket client:
# Streams 16 kHz PCM live while recording; pressing Stop immediately closes turn
# and streams tokens directly into the UI with zero Python/Streamlit rerun delay.
live_widget_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 0;
    color: #fafafa;
    background: transparent;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 1fr 1.35fr;
    gap: 24px;
    align-items: start;
  }}
  .panel {{
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 18px;
  }}
  h3 {{
    margin: 0 0 8px 0;
    font-size: 1.1rem;
  }}
  p.hint {{
    margin: 0 0 14px 0;
    font-size: 0.9rem;
    opacity: 0.8;
  }}
  .controls {{
    display: flex;
    gap: 10px;
    align-items: center;
  }}
  button {{
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s ease;
  }}
  button:disabled {{
    opacity: 0.4;
    cursor: not-allowed;
  }}
  #startBtn {{
    background: #ff4b4b;
    color: white;
  }}
  #stopBtn {{
    background: #2e7d32;
    color: white;
  }}
  .status {{
    margin-top: 12px;
    font-size: 0.85rem;
    color: #90caf9;
    min-height: 20px;
  }}
  .pulse {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #ff4b4b;
    margin-right: 6px;
    animation: blink 1s infinite;
  }}
  @keyframes blink {{
    50% {{ opacity: 0.2; }}
  }}
  #answerBox {{
    min-height: 260px;
    line-height: 1.55;
    font-size: 0.95rem;
  }}
  #answerBox pre {{
    background: #161b22;
    padding: 12px;
    border-radius: 8px;
    overflow-x: auto;
    border: 1px solid rgba(255,255,255,0.1);
  }}
  #answerBox code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.88rem;
  }}
  #answerBox h3 {{
    margin-top: 16px;
    color: #80cbc4;
  }}
</style>
</head>
<body>
<div class="grid">
  <div class="panel">
    <h3>🎙️ Live Streaming Recorder (Q#{q_num})</h3>
    <p class="hint">Press <b>Start</b> when the question begins. Audio streams in real time—press <b>Stop & Answer</b> for instant output.</p>
    <div class="controls">
      <button id="startBtn">● Start Recording</button>
      <button id="stopBtn" disabled>■ Stop & Generate Now</button>
    </div>
    <div class="status" id="statusText">Ready.</div>
  </div>

  <div class="panel">
    <h3>💡 Instant Suggested Answer</h3>
    <div id="answerBox"><em>Press Start Recording, ask your question, then hit Stop...</em></div>
  </div>
</div>

<script>
const API_KEY = {json.dumps(api_key)};
const SYSTEM_PROMPT = {json.dumps(sys_prompt)};
const TURN_PROMPT = {json.dumps(prompt_instruction)};
const MODEL = "models/gemini-2.0-flash-live-001";

let ws = null;
let audioCtx = null;
let mediaStream = null;
let processor = null;
let isRecording = false;
let accumulatedText = "";

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusText = document.getElementById("statusText");
const answerBox = document.getElementById("answerBox");

function floatTo16BitPCM(float32Array) {{
  const buffer = new ArrayBuffer(float32Array.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < float32Array.length; i++) {{
    let s = Math.max(-1, Math.min(1, float32Array[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }}
  return new Uint8Array(buffer);
}}

function downsampleBuffer(buffer, inputRate, targetRate) {{
  if (inputRate === targetRate) return buffer;
  const ratio = inputRate / targetRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {{
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0, count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {{
      accum += buffer[i];
      count++;
    }}
    result[offsetResult] = count > 0 ? accum / count : 0;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }}
  return result;
}}

function uint8ToBase64(bytes) {{
  let binary = "";
  const len = bytes.byteLength;
  for (let i = 0; i < len; i++) {{
    binary += String.fromCharCode(bytes[i]);
  }}
  return btoa(binary);
}}

startBtn.onclick = async () => {{
  try {{
    accumulatedText = "";
    answerBox.innerHTML = "<em>Listening live...</em>";
    statusText.innerHTML = '<span class="pulse"></span>Connecting live stream...';
    startBtn.disabled = true;

    const url = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent?key=${{API_KEY}}`;
    ws = new WebSocket(url);

    ws.onopen = async () => {{
      // Configure Live session for TEXT output only (fastest possible streaming)
      ws.send(JSON.stringify({{
        setup: {{
          model: MODEL,
          generationConfig: {{
            responseModalities: ["TEXT"],
            temperature: 0.3
          }},
          systemInstruction: {{
            parts: [{{ text: SYSTEM_PROMPT }}]
          }}
        }}
      }}));

      mediaStream = await navigator.mediaDevices.getUserMedia({{
        audio: {{
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true
        }}
      }});

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioCtx.createMediaStreamSource(mediaStream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);

      processor.onaudioprocess = (e) => {{
        if (!isRecording || !ws || ws.readyState !== WebSocket.OPEN) return;
        const inputData = e.inputBuffer.getChannelData(0);
        const downsampled = downsampleBuffer(inputData, audioCtx.sampleRate, 16000);
        const pcm16 = floatTo16BitPCM(downsampled);
        const b64 = uint8ToBase64(pcm16);

        ws.send(JSON.stringify({{
          realtimeInput: {{
            mediaChunks: [{{
              mimeType: "audio/pcm;rate=16000",
              data: b64
            }}]
          }}
        }}));
      }};

      source.connect(processor);
      processor.connect(audioCtx.destination);

      isRecording = true;
      stopBtn.disabled = false;
      statusText.innerHTML = '<span class="pulse"></span>Streaming audio live... Click Stop when question ends.';
    }};

    ws.onmessage = async (event) => {{
      let raw = event.data;
      if (raw instanceof Blob) {{
        raw = await raw.text();
      }}
      const msg = JSON.parse(raw);

      if (msg.serverContent && msg.serverContent.modelTurn) {{
        const parts = msg.serverContent.modelTurn.parts || [];
        for (const p of parts) {{
          if (p.text) {{
            accumulatedText += p.text;
            answerBox.innerHTML = marked.parse(accumulatedText + " ▌");
          }}
        }}
      }}

      if (msg.serverContent && msg.serverContent.turnComplete) {{
        answerBox.innerHTML = marked.parse(accumulatedText);
        statusText.textContent = "✅ Answer complete.";
        if (ws && ws.readyState === WebSocket.OPEN) {{
          ws.close();
        }}
      }}
    }};

    ws.onerror = (err) => {{
      statusText.textContent = "❌ WebSocket error. Check API key or network.";
      startBtn.disabled = false;
      stopBtn.disabled = true;
    }};

  }} catch (err) {{
    statusText.textContent = "❌ Mic error: " + err.message;
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }}
}};

stopBtn.onclick = () => {{
  isRecording = false;
  stopBtn.disabled = true;
  startBtn.disabled = false;
  statusText.textContent = "⚡ Generating answer immediately...";

  if (processor) {{
    processor.disconnect();
    processor = null;
  }}
  if (mediaStream) {{
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
  }}
  if (audioCtx) {{
    audioCtx.close();
    audioCtx = null;
  }}

  // Immediately signal end-of-turn to Gemini Live so it starts answering right away
  if (ws && ws.readyState === WebSocket.OPEN) {{
    ws.send(JSON.stringify({{
      clientContent: {{
        turns: [{{
          role: "user",
          parts: [{{ text: TURN_PROMPT }}]
        }}],
        turnComplete: true
      }}
    }}));
  }}
}};
</script>
</body>
</html>
"""

components.html(live_widget_html, height=560, scrolling=True)

# --- OPTIONAL MANUAL LOGGING TO SESSION HISTORY ---
st.divider()
with st.expander("💾 Save Last Answer to Session History (for follow-up context)", expanded=False):
    saved_q = st.text_input("Question summary", placeholder="e.g., How does Kafka guarantee message ordering?")
    saved_a = st.text_area("Paste generated answer", height=120)
    if st.button("Save Q&A to History") and saved_a.strip():
        st.session_state.history.insert(
            0,
            {
                "number": q_num,
                "question": saved_q.strip() or f"Live Question #{q_num}",
                "answer": saved_a.strip(),
                "full_display": f"**Question:** {saved_q}\n\n**Answer:**\n{saved_a}",
            },
        )
        st.rerun()

# --- PREVIOUS QUESTIONS SECTION ---
st.subheader("Previous Questions in This Session")
if not st.session_state.history:
    st.caption("No saved questions yet. Use the expander above if you want follow-ups to reference earlier Q&As.")
else:
    for item in st.session_state.history:
        with st.container(border=True):
            st.markdown(f"**Q{item['number']}:** {item['question']}")
            st.markdown(f"**Answer:**\n\n{item['answer']}")
