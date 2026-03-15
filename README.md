# AI Text Generator (Python + Streamlit + HuggingFace)

Beginner‑friendly Generative AI project built with **Python**, **Streamlit**, and **HuggingFace Transformers**.  
The app lets you type a topic or prompt and generates a paragraph or short story using a small GPT‑2 model (`distilgpt2`).

---

## Features

- **Prompt input**: Type any topic or idea.
- **HuggingFace Transformers**: Uses a text‑generation pipeline with `distilgpt2`.
- **Generation controls**:
  - Text length: **short**, **medium**, **long**.
  - **Creativity (temperature)** slider.
  - Optional **top‑k** sampling control.
- **Output display**:
  - Generated text shown in a code block with a built‑in **copy** button (from Streamlit).
  - **Download** generated text as `.txt`.
- **User experience**:
  - Loading **spinner** while generating text.
  - Simple, modern dark UI.
  - Example prompts shown in the sidebar.

---

## Project structure

- `app.py` – main Streamlit app.
- `requirements.txt` – Python dependencies.
- `README.md` – this file.

---

## Installation

1. **Create and activate a virtual environment** (recommended)

   ```bash
   # From the project folder "AI Text Generator"
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   # source .venv/bin/activate  # On macOS / Linux
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   The first run will also download the `distilgpt2` model from HuggingFace.

---

## Running the app

From the project directory:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`) in your browser.

---

## How the app works (high‑level)

### 1. Loading the model

In `app.py`, a cached function `load_text_generator()` uses `transformers.pipeline`:

- Task: `"text-generation"`.
- Model: `"distilgpt2"` (a small GPT‑2 variant that is fast and beginner‑friendly).
- `@st.cache_resource` ensures the model is loaded only once and reused across runs.

### 2. User interface (Streamlit)

- **Sidebar**:
  - Choose text length *(short, medium, long)*.
  - Set creativity *(temperature)*.
  - Adjust top‑k (advanced sampling parameter).
  - Choose writing style *(creative story, informative paragraph, motivational, or freeform)*.
  - See **example prompts**.
- **Main area**:
  - Text area for the topic/prompt (pre‑filled with an example).
  - Buttons:
    - **Generate Text** – triggers HuggingFace generation.
    - **Clear** – resets the app.
  - When generating, a **spinner** is displayed.

### 3. Text generation logic

1. Map the selected **length** to a rough number of tokens.
2. Build a more descriptive prompt using the topic and selected **style**.
3. Call the HuggingFace pipeline with:
   - `max_new_tokens` based on chosen length.
   - `temperature` from the slider.
   - `do_sample=True` (enables sampling).
   - Optional `top_k` if > 0.
4. Strip the original prompt from the model output so that you mainly see the continuation.

### 4. Displaying and exporting the result

- The generated text is shown using `st.code(...)`, which gives a convenient **copy** button.
- A `st.download_button` lets the user save the output as a `.txt` file.
- A small word count is displayed as a helpful statistic.

---

## Example prompts to try

- *Write a short story about a curious robot that discovers emotions.*
- *Explain in simple terms how neural networks learn.*
- *Give a motivational message for students preparing for exams.*
- *Describe a peaceful morning in a futuristic city.*

---

## Next steps / extensions

Some ideas to extend this project:

- Add support for different models (e.g., `gpt2`, `gpt2-medium`) via a dropdown.
- Add a **history** panel showing previous generations.
- Allow users to set a **random seed** for reproducible outputs.
- Add a simple **safety filter** (e.g., reject very short or empty prompts, detect banned words).

