# YouTube AI Summarizer

A Streamlit web application that fetches YouTube video transcripts and generates structured summaries in English or Hindi using LangChain and Groq (`openai/gpt-oss-120b`), with one-click TXT and PDF downloads.

## Features

- **Flexible YouTube URL support:** Works with standard watch links, `youtu.be` short links, mobile links (`m.youtube.com`), Shorts, embeds, and live URLs.
- **Automatic transcript selection:** Prefers Hindi (`hi`), falls back to English (`en`), and otherwise uses the first available transcript.
- **Map-reduce summarization:** Splits long transcripts into overlapping 4,000-character chunks, summarizes them in parallel with LangChain LCEL, and synthesizes a structured summary (Main Topic, Key Points, Important Insights, Final Takeaway).
- **Bilingual output:** Generate the final summary in English or Hindi.
- **Export & caching:** Download summaries as `.txt` or `.pdf` without losing on-screen results, with cached metadata and transcript lookups.

## Tech Stack

- **UI:** Streamlit
- **LLM Orchestration:** LangChain (`langchain-groq`, `langchain-core`, `langchain-text-splitters`)
- **Model:** `openai/gpt-oss-120b` via Groq API
- **Transcripts:** `youtube-transcript-api`
- **PDF Export:** ReportLab

## Getting Started

### Prerequisites

- Python 3.11 or higher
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

Open `.env` and set your `GROQ_API_KEY`.

### Run Locally

```bash
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (`master` branch).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `vaibh1975gupta/youtube-langchain` with `app.py` as the main file.
3. Under **App Settings → Secrets**, add:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

## Project Structure

```text
youtube-langchain/
├── app.py               # Streamlit application, LangChain pipeline, and PDF export
├── pyproject.toml       # Project metadata and core dependencies
├── requirements.txt     # Pinned dependencies for deployment
├── .env.example         # Environment variable template
└── README.md
```