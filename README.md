# Personal AI Chatbot (CV RAG)

A Streamlit chatbot that answers questions about your CV using Retrieval-Augmented Generation (RAG) and the Groq API.

## Project structure

```text
cv/
├── .streamlit/
│   └── config.toml      # Dual light/dark theme matching the CV design
├── app.py               # Streamlit chatbot UI
├── rag.py               # PDF/text loader, section chunker, FAISS/NumPy vector search
├── cv.pdf               # Original 2-page image-based CV
├── cv_text.md           # Companion text version of cv.pdf (editable)
├── requirements.txt     # Python dependencies
├── .env.example         # Template for your Groq API key
└── .gitignore           # Excludes .venv, .env, secrets, and caches
```

## Notes on your environment

- **Image-based `cv.pdf`:** `cv.pdf` was exported via *Print to PDF* as raster images, so `pypdf` cannot extract text directly from it. `rag.py` detects this automatically and loads `cv_text.md` instead. Edit `cv_text.md` anytime to add your LinkedIn URL or new projects. Any text-based PDF, `.txt`, or `.md` uploaded in the sidebar is parsed directly.
- **Vector search on Python 3.15:** `faiss-cpu` does not yet publish a wheel for Python 3.15, so `CVVectorIndex` automatically uses **NumPy exact cosine similarity** (mathematically identical to `faiss.IndexFlatIP` on L2-normalized vectors). If you run this project on Python 3.14 or earlier with `faiss-cpu` installed, it automatically switches to `FAISS (IndexFlatIP)`.

## Quick start

1. Create/activate your virtual environment (already set up in `.venv`):
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, invoke Python directly with `.venv\Scripts\python.exe`.

2. Install dependencies:
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Configure your Groq API key (optional for retrieval preview, required for AI answers):
   - Copy `.env.example` to `.env`:
     ```powershell
     Copy-Item .env.example .env
     ```
   - Put your real key into `.env`:
     ```env
     GROQ_API_KEY=gsk_your_real_key_here
     GROQ_MODEL=openai/gpt-oss-120b
     ```
   - Or paste the key directly into the sidebar **Groq API key** box for the current browser session.
   - **Never commit `.env` or real API keys to GitHub.**

4. Run the chatbot:
   ```powershell
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
