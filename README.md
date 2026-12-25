# YouTube AI Summarizer & Video Q&A (RAG)

A Streamlit web application that summarizes YouTube videos in English or Hindi using **Gemini (`gemini-2.5-flash`)** and lets you chat with video transcripts using a **FAISS** vector database, **HuggingFace multilingual embeddings**, and **Groq (`openai/gpt-oss-20b`)**.

## Features

- **Flexible YouTube URL support:** Works with standard watch links, `youtu.be` short links, mobile links (`m.youtube.com`), Shorts, embeds, and live URLs.
- **Automatic transcript selection:** Prefers Hindi (`hi`), falls back to English (`en`), and otherwise uses the first available transcript.
- **Long-context summarization (Gemini):** Summarizes most videos in a single pass with `gemini-2.5-flash`, with automatic map-reduce chunking for ultra-long transcripts and automatic HTTP 429 retry handling.
- **Chat with Video (FAISS RAG):** Chunks transcripts, embeds them locally with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, indexes them in FAISS, and answers follow-up questions using `openai/gpt-oss-20b` on Groq.
- **Bilingual output & exports:** Generate summaries and answers in English or Hindi, and download summaries as `.txt` or `.pdf` without clearing on-screen results.

## Tech Stack

- **UI:** Streamlit
- **Summarization LLM:** `gemini-2.5-flash` (`langchain-google-genai`)
- **RAG Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (`langchain-huggingface`)
- **Vector Database:** FAISS (`faiss-cpu`, `langchain-community`)
- **RAG Chat LLM:** `openai/gpt-oss-20b` via Groq (`langchain-groq`)
- **Transcripts & PDF:** `youtube-transcript-api`, ReportLab

## Getting Started

### Prerequisites

- Python 3.11 or higher
- A [Google Gemini API key](https://aistudio.google.com/apikey)
- A [Groq API key](https://console.groq.com/)

### Installation

1. Clone the repository:

```bash
git clone [https://github.com/vaibh1975gupta/youtube-langchain.git](https://github.com/vaibh1975gupta/youtube-langchain.git)
cd youtube-langchain
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows (Git Bash)
source .venv/Scripts/activate
# macOS / Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

```bash
cp .env.example .env
```

Open `.env` and add both keys:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### Run Locally

```bash
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (`master` branch).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `vaibh1975gupta/youtube-langchain` with `app.py` as the main file.
3. Under **App Settings → Secrets**, add:

```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
GROQ_API_KEY = "your_groq_api_key_here"
```

## Project Structure

```text
youtube-langchain/
├── app.py               # Streamlit app, Gemini summarizer, FAISS RAG chat, and PDF export
├── pyproject.toml       # Project metadata and core dependencies
├── requirements.txt     # Dependencies for deployment
├── .env.example         # Environment variable template
└── README.md
```