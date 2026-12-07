        st.session_state.last_processed_hash = audio_hash
        with col2:
            try:
                answer_container.markdown("_Sending audio..._")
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
                    f"Q{q_num}: Transcribe briefly, then provide Spoken Elaboration (Point-by-Point) "
                    "as exactly 5 slightly elaborated points in natural, readable language (not forced into first person), "
                    "followed by Code, Syntax & Example. Do not include Short Bullet Points."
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
