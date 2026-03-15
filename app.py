import textwrap

import streamlit as st
from transformers import pipeline


@st.cache_resource(show_spinner=True)
def load_text_generator():
    """
    Load and cache the HuggingFace text-generation pipeline.

    We use the smaller 'distilgpt2' model so that it:
    - downloads faster,
    - runs comfortably on most laptops/CPUs.
    """
    return pipeline(
        "text-generation",
        model="distilgpt2",
    )


def map_length_to_tokens(length_choice: str) -> int:
    """
    Convert a human-friendly length choice into token count.
    Kept modest so generation is faster and more coherent (small models drift on long outputs).
    """
    mapping = {
        "Short (1–2 sentences)": 30,
        "Medium (one paragraph)": 55,
        "Long (short story)": 90,
    }
    return mapping.get(length_choice, 55)


def _topic_to_subject(topic: str) -> str:
    """Extract a short subject from a topic (e.g. 'write a story about a robot' -> 'a robot')."""
    t = topic.lower().strip().rstrip(".")
    for prefix in ("write a story about ", "write about ", "a story about ", "about "):
        if t.startswith(prefix):
            t = t[len(prefix) :].strip()
            break
    return t or topic.strip()


def build_prompt(user_topic: str, style_choice: str) -> str:
    """
    Build a prompt that GPT-2 can complete well.
    GPT-2 is a completion model, not an instruction follower—it works best when the prompt
    looks like the start of a real sentence or paragraph, so it "continues" naturally.
    """
    base = user_topic.strip()
    base = " ".join(base.split())
    if base and not base.endswith("."):
        base += "."

    # For beginners, default to very simple explanations
    if style_choice == "Informative paragraph":
        # e.g. topic "Artificial Intelligence" ->
        # prompt: "Explain in very simple words what Artificial Intelligence is.\n\nArtificial Intelligence is"
        topic_clean = base.rstrip(".")
        if not topic_clean[0:1].isupper():
            topic_clean = topic_clean.capitalize()
        return (
            f"Explain in very simple words what {topic_clean} is.\n\n"
            f"{topic_clean} is"
        )
    if style_choice == "Creative story":
        subject = _topic_to_subject(base)
        if not subject[0:1].isupper():
            subject = subject.capitalize()
        return f"Once upon a time, {subject}"
    if style_choice == "Motivational":
        start = base.rstrip(".")
        if not start[0:1].isupper():
            start = start.capitalize()
        return f"Remember: {start}"
    return base


def main():
    # ===== Page configuration =====
    st.set_page_config(
        page_title="Beginner AI Text Generator",
        page_icon="📝",
        layout="centered",
    )

    # ===== Custom simple styling =====
    st.markdown(
        """
        <style>
        .main {
            background-color: #0f172a;
            color: #e5e7eb;
        }
        .stApp {
            background: radial-gradient(circle at top, #1f2937 0, #020617 55%);
        }
        .title-text {
            font-size: 2.4rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #a855f7);
            -webkit-background-clip: text;
            color: transparent;
        }
        .subtitle-text {
            color: #9ca3af;
            font-size: 0.95rem;
        }
        .prompt-label {
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ===== Sidebar settings =====
    st.sidebar.title("⚙️ Settings")

    length_choice = st.sidebar.radio(
        "Text length",
        options=[
            "Short (1–2 sentences)",
            "Medium (one paragraph)",
            "Long (short story)",
        ],
        index=1,
        help="Shorter = faster and often more coherent with this small model.",
    )

    temperature = st.sidebar.slider(
        "Creativity (temperature)",
        min_value=0.2,
        max_value=1.2,
        value=0.7,
        step=0.1,
        help="Lower = more focused and coherent. Higher = more creative but risk of nonsense.",
    )

    top_k = st.sidebar.slider(
        "Top-k sampling",
        min_value=0,
        max_value=80,
        value=40,
        step=5,
        help="Lower = faster and more focused. 0 = use model default.",
    )

    style_choice = st.sidebar.selectbox(
        "Writing style",
        options=["Informative paragraph", "Creative story", "Motivational", "Freeform"],
        index=0,
        help="For beginners, start with 'Informative paragraph' and a low temperature.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Tips:** Short length + lower creativity = faster and more coherent. "
        "Use a clear topic (e.g. \"artificial intelligence\", \"a robot who learns to feel\")."
    )

    # ===== Main content =====
    st.markdown('<div class="title-text">AI Text Generator</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle-text">'
        "Enter any topic or idea and let a small GPT‑2 model generate a paragraph or short story for you."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="prompt-label">1. Enter a topic or prompt</div>', unsafe_allow_html=True)
    user_topic = st.text_area(
        label="Topic or prompt",
        value="Write a short story about a curious robot that discovers emotions.",
        height=120,
        label_visibility="collapsed",
        help="Describe what you want the AI to write about.",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        generate_clicked = st.button("✨ Generate Text", type="primary", use_container_width=True)
    with col2:
        clear_clicked = st.button("🧹 Clear", use_container_width=True)

    if clear_clicked:
        # Easiest way to reset the app state for beginners
        st.experimental_rerun()

    generated_text = ""

    if generate_clicked:
        if not user_topic.strip():
            st.warning("Please enter a topic or prompt first.")
        else:
            # Build full prompt and generate text
            full_prompt = build_prompt(user_topic, style_choice)
            max_tokens = map_length_to_tokens(length_choice)

            generator = load_text_generator()

            generation_kwargs = {
                "max_new_tokens": max_tokens,
                "temperature": float(temperature),
                "do_sample": True,
                "pad_token_id": generator.tokenizer.eos_token_id,
                "repetition_penalty": 1.15,
            }
            if top_k > 0:
                generation_kwargs["top_k"] = int(top_k)

            with st.spinner("Generating text…"):
                outputs = generator(
                    full_prompt,
                    **generation_kwargs,
                )

            raw_output = outputs[0]["generated_text"]
            # Remove the original prompt to keep only the continuation
            if raw_output.startswith(full_prompt):
                continuation = raw_output[len(full_prompt) :].strip()
            else:
                continuation = raw_output.strip()

            generated_text = full_prompt + "\n\n" + continuation

            st.markdown("### Generated text")
            # st.code automatically adds a copy button in Streamlit
            st.code(generated_text)

            # Download button
            st.download_button(
                label="💾 Download text",
                data=generated_text,
                file_name="generated_text.txt",
                mime="text/plain",
            )

            # Simple word count / stats
            word_count = len(generated_text.split())
            st.caption(f"Approx. {word_count} words generated.")

    # If nothing has been generated yet, show some guidance
    if not generated_text and not generate_clicked:
        st.info(
            "To get started, keep the example prompt or write your own topic, "
            "then click **Generate Text**."
        )


if __name__ == "__main__":
    main()

