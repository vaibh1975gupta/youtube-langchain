import json
import os
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
from xml.sax.saxutils import escape

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Image, Paragraph, SimpleDocTemplate, Spacer
from youtube_transcript_api import YouTubeTranscriptApi

# Load environment variables
load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"


# -----------------------------
# Prompts & LangChain Chains
# -----------------------------

CHUNK_PROMPT = ChatPromptTemplate.from_template(
    """
    You are an expert YouTube video summarizer.

    Summarize the following section of a YouTube transcript.

    Transcript section:
    {transcript}

    Extract:
    - Important points
    - Key facts
    - Important insights

    Do not add information that is not present in the transcript.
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


@st.cache_resource
def get_chains():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your .env file or environment variables."
        )

    model = ChatGroq(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=0.3,
    )

    chunk_chain = CHUNK_PROMPT | model | StrOutputParser()
    final_chain = FINAL_PROMPT | model | StrOutputParser()
    return chunk_chain, final_chain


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
# Summarizer
# -----------------------------

def summarize_youtube(url: str, output_language: str) -> tuple[str, int, str, dict]:
    chunk_chain, final_chain = get_chains()
    video_info = get_video_info(url)
    transcript, language = get_transcript(url)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200,
    )
    chunks = splitter.split_text(transcript)

    if len(chunks) == 1:
        chunk_summaries = [chunk_chain.invoke({"transcript": chunks[0]})]
    else:
        chunk_summaries = chunk_chain.batch(
            [{"transcript": chunk} for chunk in chunks],
            config={"max_concurrency": 4},
        )

    summaries = "\n\n".join(
        f"Section {i}:\n{summary}"
        for i, summary in enumerate(chunk_summaries, start=1)
    )

    result = final_chain.invoke(
        {
            "summaries": summaries,
            "output_language": output_language,
        }
    )

    return result, len(chunks), language, video_info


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
st.write("Summarize YouTube videos using LangChain + Groq.")

url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=...",
)
output_language = st.selectbox(
    "Summary Language",
    ["English", "Hindi"],
)

if st.button("🚀 Generate Summary", type="primary"):
    if not url.strip():
        st.warning("Please enter a YouTube URL.")
    else:
        try:
            with st.spinner("Loading transcript and generating summary..."):
                result, total_chunks, language, video_info = summarize_youtube(
                    url,
                    output_language,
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

# Render persisted summary so download buttons don't wipe the screen
summary_data = st.session_state.get("summary_data")
if summary_data:
    video_info = summary_data["video_info"]
    result = summary_data["result"]

    st.success(
        f"Summary generated successfully! "
        f"Transcript language: {summary_data['language']} | "
        f"Processed {summary_data['total_chunks']} chunks."
    )

    st.markdown("## 📺 YouTube Video")
    st.image(video_info["thumbnail"], use_container_width=True)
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
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="📕 Download PDF",
            data=summary_data["pdf_bytes"],
            file_name="youtube_summary.pdf",
            mime="application/pdf",
            use_container_width=True,
        )