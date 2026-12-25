import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
from xml.sax.saxutils import escape

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Image, Paragraph, SimpleDocTemplate, Spacer
from youtube_transcript_api import YouTubeTranscriptApi

# Load environment variables from .env
load_dotenv()

GEMINI_MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RAG_OPEN_SOURCE_MODEL = "openai/gpt-oss-20b"  # Open-weight model via Groq API
SINGLE_PASS_CHAR_LIMIT = 120000
CHUNK_SIZE = 40000
CHUNK_OVERLAP = 500
RAG_CHUNK_SIZE = 1500
RAG_CHUNK_OVERLAP = 200
RAG_TOP_K = 4
MAX_RETRIES = 4


# -----------------------------
# Prompts & LangChain Chains
# -----------------------------

DIRECT_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """
    You are an expert YouTube video summarizer.

    Summarize the following YouTube transcript in {output_language}.

    Transcript:
    {transcript}

    Create the final output in {output_language} with:

    1. Main Topic
    2. Key Points
    3. Important Insights
    4. Final Takeaway

    Rules:
    - Write the complete summary in {output_language}.
    - Remove repetition.
    - Keep it clear and concise.
    - Do not add information that is not present in the transcript.
    """
)

CHUNK_PROMPT = ChatPromptTemplate.from_template(
    """
    You are an expert YouTube video summarizer.

    Summarize the following section of a YouTube transcript concisely.

    Transcript section:
    {transcript}

    Extract:
    - Important points
    - Key facts
    - Important insights

    Rules:
    - Be concise (bullet points only).
    - Do not add information that is not present in the transcript.
    """
)

FINAL_PROMPT = ChatPromptTemplate.from_template(
    """
    You are an expert YouTube video summarizer.

    Combine the following section summaries into one final summary.

    Section summaries:
    {summaries}

    Output language:
    {output_language}

    Create the final output in {output_language} with:

    1. Main Topic
    2. Key Points
    3. Important Insights
    4. Final Takeaway

    Rules:
    - Write the complete summary in {output_language}.
    - Remove repetition.
    - Keep it clear and concise.
    - Do not add information that is not present in the transcript.
    """
)

CHAT_PROMPT = ChatPromptTemplate.from_template(
    """
    You are a helpful assistant answering questions about a YouTube video using only the provided transcript excerpts.

    Video title: {title}
    Channel: {author}
    Output language: {output_language}

    Relevant transcript excerpts:
    {context}

    Recent conversation:
    {history}

    User question:
    {question}

    Rules:
    - Answer clearly and concisely in {output_language}.
    - Base your answer strictly on the transcript excerpts above.
    - If the answer is not present in the excerpts, say so honestly rather than guessing.
    """
)


def _get_gemini_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add GEMINI_API_KEY to your .env file or Streamlit Secrets."
        )
    return api_key


@st.cache_resource
def get_summary_model() -> ChatGoogleGenerativeAI:
    api_key = _get_gemini_api_key()
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL_NAME,
        google_api_key=api_key,
        temperature=0.3,
    )


@st.cache_resource
def get_summary_chains():
    summary_model = get_summary_model()
    direct_chain = DIRECT_SUMMARY_PROMPT | summary_model | StrOutputParser()
    chunk_chain = CHUNK_PROMPT | summary_model | StrOutputParser()
    final_chain = FINAL_PROMPT | summary_model | StrOutputParser()
    return direct_chain, chunk_chain, final_chain


@st.cache_resource
def get_chat_chain():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add GROQ_API_KEY to your .env file or Streamlit Secrets for RAG Chat."
        )

    chat_model = ChatGroq(
        model=RAG_OPEN_SOURCE_MODEL,
        api_key=api_key,
        temperature=0.2,
        max_tokens=600,
    )
    return CHAT_PROMPT | chat_model | StrOutputParser()


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def _extract_text_content(response) -> str:
    """Safely extract plain text from a LangChain AIMessage or string response."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _build_youtube_video_message(video_id: str, prompt_text: str) -> HumanMessage:
    """Build a multimodal HumanMessage so Gemini processes the public YouTube URL directly."""
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt_text},
            {
                "type": "video",
                "url": canonical_url,
                "mime_type": "video/mp4",
            },
        ]
    )


def _invoke_with_retry(
    runnable,
    payload: dict | list,
    status_label: str,
    on_wait: Callable[[str], None] | None = None,
):
    """Invoke a LangChain runnable with automatic backoff on HTTP 429 rate limits."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            error_text = str(exc)
            is_rate_limit = (
                "429" in error_text
                or "resource_exhausted" in error_text.lower()
                or "rate_limit" in error_text.lower()
            )
            if not is_rate_limit or attempt == MAX_RETRIES:
                raise

            match = re.search(r"(?:try|retry) again in ([\d.]+)s", error_text, re.IGNORECASE)
            wait_seconds = (float(match.group(1)) + 1.0) if match else float(8 * attempt)
            wait_seconds = min(wait_seconds, 60.0)

            if on_wait:
                on_wait(
                    f"Rate limit reached during {status_label} — waiting "
                    f"{wait_seconds:.1f}s (retry {attempt}/{MAX_RETRIES})..."
                )
            time.sleep(wait_seconds)

    raise RuntimeError(f"Failed during {status_label} after {MAX_RETRIES} retries.")


# -----------------------------
# YouTube Helpers
# -----------------------------

def get_video_id(url: str) -> str | None:
    parsed_url = urlparse(url.strip())
    host = (parsed_url.hostname or "").lower()
    path_parts = [part for part in parsed_url.path.split("/") if part]

    if host in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]
        if len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live"}:
            return path_parts[1]

    if host == "youtu.be" and path_parts:
        return path_parts[0]

    return None


def _resolve_thumbnail_url(video_id: str) -> str:
    maxres_url = f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
    hq_url = f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"

    try:
        req = Request(maxres_url, method="HEAD")
        with urlopen(req, timeout=5) as response:
            if response.status == 200:
                return maxres_url
    except Exception:
        pass

    return hq_url


@st.cache_data(ttl=3600, show_spinner=False)
def get_video_info(url: str) -> dict:
    video_id = get_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    thumbnail_url = _resolve_thumbnail_url(video_id)
    oembed_url = (
        f"https://www.youtube.com/oembed"
        f"?url=https://www.youtube.com/watch?v={video_id}"
        f"&format=json"
    )

    try:
        with urlopen(oembed_url, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        title = data.get("title", "YouTube Video")
        author = data.get("author_name", "Unknown Channel")
    except Exception:
        title = "YouTube Video"
        author = "Unknown Channel"

    return {
        "video_id": video_id,
        "title": title,
        "author": author,
        "thumbnail": thumbnail_url,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def get_transcript(url: str) -> tuple[str, str]:
    video_id = get_video_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    api = YouTubeTranscriptApi()
    transcripts = list(api.list(video_id))

    # Prefer Hindi, then English, then first available transcript
    for lang_code, label in (("hi", "Hindi"), ("en", "English")):
        for transcript in transcripts:
            if transcript.language_code == lang_code:
                fetched = transcript.fetch()
                text = " ".join(snippet.text for snippet in fetched)
                return text, label

    if transcripts:
        selected = transcripts[0]
        fetched = selected.fetch()
        text = " ".join(snippet.text for snippet in fetched)
        return text, selected.language

    raise ValueError("No transcript available for this video.")


# -----------------------------
# Summarizer (Gemini + Direct YouTube URL Fallback)
# -----------------------------

def _summarize_video_directly_with_gemini(
    video_info: dict,
    output_language: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> str:
    """Fallback when YouTube blocks cloud IPs or disables transcripts."""
    summary_model = get_summary_model()
    prompt_text = f"""
You are an expert YouTube video summarizer.

Watch and listen to this YouTube video and summarize it in {output_language}.

Video title: {video_info['title']}
Channel: {video_info['author']}

Create the final output in {output_language} with:

1. Main Topic
2. Key Points
3. Important Insights
4. Final Takeaway

Rules:
- Write the complete summary in {output_language}.
- Remove repetition.
- Keep it clear and concise.
- Do not add information that is not present in the video.
""".strip()

    message = _build_youtube_video_message(video_info["video_id"], prompt_text)
    response = _invoke_with_retry(
        summary_model,
        [message],
        status_label="direct video summary",
        on_wait=(lambda msg: on_progress(0.45, msg)) if on_progress else None,
    )
    return _extract_text_content(response)


def summarize_youtube(
    url: str,
    output_language: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[str, int, str, dict]:
    direct_chain, chunk_chain, final_chain = get_summary_chains()

    if on_progress:
        on_progress(0.1, "Fetching video details and transcript...")

    video_info = get_video_info(url)

    try:
        transcript, language = get_transcript(url)
    except Exception:
        # Cloud datacenter IPs are often blocked by YouTube; let Gemini process the URL directly
        if on_progress:
            on_progress(
                0.35,
                "Transcript unavailable on this server — analyzing video directly with Gemini...",
            )

        result = _summarize_video_directly_with_gemini(
            video_info=video_info,
            output_language=output_language,
            on_progress=on_progress,
        )

        if on_progress:
            on_progress(1.0, "Done!")

        return result, 1, "Direct Video (Gemini)", video_info

    # Gemini's large context window handles most videos in a single API call
    if len(transcript) <= SINGLE_PASS_CHAR_LIMIT:
        if on_progress:
            on_progress(0.45, "Generating summary with Gemini...")

        result = _invoke_with_retry(
            direct_chain,
            {
                "transcript": transcript,
                "output_language": output_language,
            },
            status_label="summary",
            on_wait=(lambda msg: on_progress(0.45, msg)) if on_progress else None,
        )

        if on_progress:
            on_progress(1.0, "Done!")

        return result, 1, language, video_info

    # Fall back to map-reduce chunking only for very long transcripts
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(transcript)
    total_chunks = len(chunks)

    chunk_summaries = []
    for i, chunk in enumerate(chunks, start=1):
        step_fraction = 0.15 + 0.65 * ((i - 1) / max(total_chunks, 1))
        if on_progress:
            on_progress(step_fraction, f"Summarizing chunk {i}/{total_chunks}...")

        summary = _invoke_with_retry(
            chunk_chain,
            {"transcript": chunk},
            status_label=f"chunk {i}/{total_chunks}",
            on_wait=(
                (lambda msg, frac=step_fraction: on_progress(frac, msg))
                if on_progress
                else None
            ),
        )
        chunk_summaries.append(summary)

    summaries = "\n\n".join(
        f"Section {i}:\n{summary}"
        for i, summary in enumerate(chunk_summaries, start=1)
    )

    if on_progress:
        on_progress(0.85, "Generating final summary...")

    result = _invoke_with_retry(
        final_chain,
        {
            "summaries": summaries,
            "output_language": output_language,
        },
        status_label="final summary",
        on_wait=(lambda msg: on_progress(0.85, msg)) if on_progress else None,
    )

    if on_progress:
        on_progress(1.0, "Done!")

    return result, total_chunks, language, video_info


# -----------------------------
# FAISS Vector Database RAG (with Gemini Direct Video Fallback)
# -----------------------------

@st.cache_resource(show_spinner=False)
def get_video_vectorstore(video_id: str, transcript: str) -> FAISS:
    """Chunk, embed with HuggingFace Multilingual Embeddings, and index a video transcript in FAISS."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=RAG_CHUNK_SIZE,
        chunk_overlap=RAG_CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(transcript)
    embeddings = get_embeddings()
    return FAISS.from_texts(chunks, embedding=embeddings)


def _answer_video_question_directly_with_gemini(
    video_info: dict,
    question: str,
    output_language: str,
    history_text: str,
) -> str:
    """Fallback Q&A using Gemini direct YouTube URL understanding when transcripts are blocked."""
    summary_model = get_summary_model()
    prompt_text = f"""
You are a helpful assistant answering questions about this YouTube video using only what is in the video.

Video title: {video_info['title']}
Channel: {video_info['author']}
Output language: {output_language}

Recent conversation:
{history_text}

User question:
{question}

Rules:
- Answer clearly and concisely in {output_language}.
- Base your answer strictly on the video content.
- If the answer is not covered in the video, say so honestly rather than guessing.
""".strip()

    message = _build_youtube_video_message(video_info["video_id"], prompt_text)
    response = _invoke_with_retry(
        summary_model,
        [message],
        status_label="direct video Q&A",
    )
    return _extract_text_content(response)


def answer_video_question(
    url: str,
    question: str,
    output_language: str,
    chat_history: list[dict],
) -> tuple[str, dict]:
    video_info = get_video_info(url)

    recent_turns = chat_history[-6:]
    history_text = (
        "\n".join(
            f"{'User' if msg['role'] == 'user' else 'Assistant'}: {msg['content']}"
            for msg in recent_turns
        )
        if recent_turns
        else "None"
    )

    try:
        transcript, _ = get_transcript(url)
    except Exception:
        answer = _answer_video_question_directly_with_gemini(
            video_info=video_info,
            question=question,
            output_language=output_language,
            history_text=history_text,
        )
        return answer, video_info

    chat_chain = get_chat_chain()
    vectorstore = get_video_vectorstore(video_info["video_id"], transcript)
    relevant_docs = vectorstore.similarity_search(question, k=RAG_TOP_K)
    context = "\n\n---\n\n".join(
        f"[Excerpt {i}]\n{doc.page_content}"
        for i, doc in enumerate(relevant_docs, start=1)
    )

    answer = _invoke_with_retry(
        chat_chain,
        {
            "title": video_info["title"],
            "author": video_info["author"],
            "output_language": output_language,
            "context": context,
            "history": history_text,
            "question": question,
        },
        status_label="video Q&A",
    )
    return answer, video_info


# -----------------------------
# PDF Export
# -----------------------------

def _get_pdf_font_name() -> str:
    """Use a Devanagari-capable font if available on the system; otherwise Helvetica."""
    registered = set(pdfmetrics.getRegisteredFontNames())
    if "AppUnicodeFont" in registered:
        return "AppUnicodeFont"

    candidate_paths = [
        Path(__file__).resolve().parent / "NotoSansDevanagari-Regular.ttf",
        Path("C:/Windows/Fonts/Nirmala.ttf"),
        Path("C:/Windows/Fonts/mangal.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf"),
    ]

    for font_path in candidate_paths:
        if font_path.is_file():
            try:
                pdfmetrics.registerFont(TTFont("AppUnicodeFont", str(font_path)))
                return "AppUnicodeFont"
            except Exception:
                continue

    return "Helvetica"


def _markdown_inline_to_rl(text: str) -> str:
    """Escape XML special characters and convert basic **bold** syntax for ReportLab."""
    safe = escape(text)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return safe


def create_pdf(text: str, video_info: dict) -> bytes:
    font_name = _get_pdf_font_name()
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SummaryTitle",
        parent=base_styles["Title"],
        fontName=font_name,
        fontSize=18,
        leading=22,
    )
    heading_style = ParagraphStyle(
        "SummaryHeading",
        parent=base_styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        leading=18,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "SummaryBody",
        parent=base_styles["BodyText"],
        fontName=font_name,
        fontSize=10,
        leading=15,
    )

    story = [
        Paragraph(escape(video_info["title"]), title_style),
        Spacer(1, 10),
        Paragraph(f"Channel: {escape(video_info['author'])}", body_style),
        Spacer(1, 15),
    ]

    # Thumbnail
    try:
        with urlopen(video_info["thumbnail"], timeout=10) as response:
            image_data = response.read()
        story.append(Image(BytesIO(image_data), width=450, height=253))
        story.append(Spacer(1, 20))
    except Exception:
        pass

    story.append(HRFlowable(width="100%", thickness=1))
    story.append(Spacer(1, 15))

    # Summary lines with basic Markdown handling
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#"):
            heading_text = line.lstrip("#").strip()
            story.append(Paragraph(_markdown_inline_to_rl(heading_text), heading_style))
        elif line.startswith(("- ", "* ")):
            bullet_text = line[2:].strip()
            story.append(
                Paragraph(f"&bull; {_markdown_inline_to_rl(bullet_text)}", body_style)
            )
            story.append(Spacer(1, 6))
        else:
            story.append(Paragraph(_markdown_inline_to_rl(line), body_style))
            story.append(Spacer(1, 8))

    doc.build(story)
    return buffer.getvalue()


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="YouTube AI Summarizer",
    page_icon="🎬",
    layout="centered",
)

st.title("🎬 YouTube AI Summarizer")
st.write(
    "Summarize videos with Gemini and chat with transcripts using FAISS Vector RAG + GPT-OSS (Groq)."
)

url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=...",
)
output_language = st.selectbox(
    "Output Language",
    ["English", "Hindi"],
)

# Reset chat history when switching to a different video
current_video_id = get_video_id(url) if url.strip() else None
if current_video_id and st.session_state.get("chat_video_id") != current_video_id:
    st.session_state["chat_video_id"] = current_video_id
    st.session_state["chat_history"] = []

summary_tab, chat_tab = st.tabs(["📋 Summary (Gemini)", "💬 Chat with Video (FAISS RAG)"])

with summary_tab:
    if st.button("🚀 Generate Summary", type="primary"):
        if not url.strip():
            st.warning("Please enter a YouTube URL.")
        else:
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def update_progress(fraction: float, message: str) -> None:
                progress_bar.progress(min(max(fraction, 0.0), 1.0))
                status_text.caption(message)

            try:
                result, total_chunks, language, video_info = summarize_youtube(
                    url,
                    output_language,
                    on_progress=update_progress,
                )
                pdf_bytes = create_pdf(result, video_info)

                st.session_state["summary_data"] = {
                    "result": result,
                    "total_chunks": total_chunks,
                    "language": language,
                    "video_info": video_info,
                    "pdf_bytes": pdf_bytes,
                }
            except Exception as exc:
                st.session_state.pop("summary_data", None)
                st.error(f"Something went wrong:\n\n{exc}")
            finally:
                progress_bar.empty()
                status_text.empty()

    summary_data = st.session_state.get("summary_data")
    if summary_data:
        video_info = summary_data["video_info"]
        result = summary_data["result"]

        st.success(
            f"Summary generated successfully! "
            f"Source: {summary_data['language']} | "
            f"Processed {summary_data['total_chunks']} chunk(s)."
        )

        st.markdown("## 📺 YouTube Video")
        st.image(video_info["thumbnail"], width="stretch")
        st.subheader(video_info["title"])
        st.caption(f"Channel: {video_info['author']}")

        st.markdown("## 📋 YouTube Summary")
        st.markdown(result)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                label="📄 Download TXT",
                data=result,
                file_name="youtube_summary.txt",
                mime="text/plain",
                width="stretch",
            )
        with col2:
            st.download_button(
                label="📕 Download PDF",
                data=summary_data["pdf_bytes"],
                file_name="youtube_summary.pdf",
                mime="application/pdf",
                width="stretch",
            )

with chat_tab:
    if not url.strip():
        st.info("Paste a YouTube URL above to start asking questions about the video.")
    else:
        chat_history = st.session_state.setdefault("chat_history", [])

        for message in chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        with st.form("video_chat_form", clear_on_submit=True):
            question = st.text_input(
                "Ask a question about this video",
                placeholder="e.g., What are the main tools mentioned in this video?",
            )
            col_ask, col_clear = st.columns([3, 1])
            with col_ask:
                submitted = st.form_submit_button("Ask", type="primary", width="stretch")
            with col_clear:
                cleared = st.form_submit_button("Clear Chat", width="stretch")

        if cleared:
            st.session_state["chat_history"] = []
            st.rerun()

        if submitted and question.strip():
            try:
                with st.spinner("Analyzing video and generating answer..."):
                    answer, _ = answer_video_question(
                        url=url,
                        question=question.strip(),
                        output_language=output_language,
                        chat_history=chat_history,
                    )
                chat_history.append({"role": "user", "content": question.strip()})
                chat_history.append({"role": "assistant", "content": answer})
                st.rerun()
            except Exception as exc:
                st.error(f"Could not answer question:\n\n{exc}")