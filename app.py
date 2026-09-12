import os
import json
from urllib.request import urlopen
from langchain_groq import ChatGroq
import streamlit as st
from dotenv import load_dotenv
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import Image, HRFlowable
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import RecursiveCharacterTextSplitter
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi

# Load environment variables
load_dotenv()


# -----------------------------
# LangChain Model
# -----------------------------

model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)

# -----------------------------
# Chunk Summary Prompt
# -----------------------------

chunk_prompt = ChatPromptTemplate.from_template(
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


# -----------------------------
# Final Summary Prompt
# -----------------------------
final_prompt = ChatPromptTemplate.from_template(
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


# -----------------------------
# LangChain Chains
# -----------------------------

chunk_chain = chunk_prompt | model | StrOutputParser()

final_chain = final_prompt | model | StrOutputParser()
def get_video_id(url):
    parsed_url = urlparse(url)

    if parsed_url.hostname in ["www.youtube.com", "youtube.com"]:
        return parse_qs(parsed_url.query).get("v", [None])[0]

    if parsed_url.hostname == "youtu.be":
        return parsed_url.path.strip("/")

    return None

def get_video_info(url):
    video_id = get_video_id(url)

    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    thumbnail_url = (
        f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg"
    )

    # Get YouTube metadata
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
        "thumbnail": thumbnail_url
    }

def get_transcript(url):
    video_id = get_video_id(url)

    if not video_id:
        raise ValueError("Invalid YouTube URL.")

    api = YouTubeTranscriptApi()

    transcript_list = api.list(video_id)
    transcripts = list(transcript_list)

    # Prefer Hindi
    for transcript in transcripts:
        if transcript.language_code == "hi":
            fetched = transcript.fetch()

            text = " ".join(
                snippet.text
                for snippet in fetched
            )

            return text, "Hindi"

    # Then English
    for transcript in transcripts:
        if transcript.language_code == "en":
            fetched = transcript.fetch()

            text = " ".join(
                snippet.text
                for snippet in fetched
            )

            return text, "English"

    # Fallback
    if transcripts:
        selected = transcripts[0]
        fetched = selected.fetch()

        text = " ".join(
            snippet.text
            for snippet in fetched
        )

        return text, selected.language

    raise ValueError("No transcript available for this video.")
# -----------------------------
# YouTube Summarizer Function
# -----------------------------

def summarize_youtube(url,output_language):
    video_info = get_video_info(url)

    # Load transcript
    transcript, language = get_transcript(url)

    # Split transcript
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(transcript)

    # Summarize chunks
    chunk_summaries = []

    for i, chunk in enumerate(chunks, start=1):

        summary = chunk_chain.invoke({
            "transcript": chunk
        })

        chunk_summaries.append(summary)

    # Combine summaries
    summaries = "\n\n".join(
        f"Section {i}:\n{summary}"
        for i, summary in enumerate(
            chunk_summaries,
            start=1
        )
    )

    # Final summary
    result = final_chain.invoke({
    "summaries": summaries,
    "output_language": output_language
})

    return result, len(chunks), language, video_info

def create_pdf(text, video_info):
    font_path = "NotoSansDevanagari-Regular.ttf"

    pdfmetrics.registerFont(
        TTFont("NotoDevanagari", font_path)
    )

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    styles["BodyText"].fontName = "NotoDevanagari"
    styles["BodyText"].fontSize = 10
    styles["BodyText"].leading = 15

    styles["Title"].fontName = "NotoDevanagari"
    styles["Title"].fontSize = 18
    styles["Title"].leading = 22

    story = []

    # Title
    story.append(
        Paragraph(
            video_info["title"],
            styles["Title"]
        )
    )

    story.append(Spacer(1, 10))

    # Channel
    story.append(
        Paragraph(
            f"Channel: {video_info['author']}",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 15))

    # Thumbnail
    try:
        with urlopen(video_info["thumbnail"], timeout=10) as response:
            image_data = response.read()

        image = Image(
            BytesIO(image_data),
            width=450,
            height=250
        )

        story.append(image)
        story.append(Spacer(1, 20))

    except Exception:
        pass

    story.append(
        HRFlowable(width="100%", thickness=1)
    )

    story.append(Spacer(1, 15))

    # Summary
    for line in text.split("\n"):
        if line.strip():
            story.append(
                Paragraph(
                    line.replace("&", "&amp;"),
                    styles["BodyText"]
                )
            )
            story.append(Spacer(1, 8))

    doc.build(story)

    return buffer.getvalue()
# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="YouTube AI Summarizer",
    page_icon="🎬",
    layout="centered"
)


st.title("🎬 YouTube AI Summarizer")

st.write(
    "Summarize YouTube videos using "
    "LangChain + OpenRouter."
)


url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=..."
)
output_language = st.selectbox(
    "Summary Language",
    ["English", "Hindi"]
)

if st.button(
    "🚀 Generate Summary",
    type="primary"
):

    if not url.strip():

        st.warning("Please enter a YouTube URL.")

    else:

        try:

            with st.spinner(
                "Loading transcript and generating summary..."
            ):

                result, total_chunks, language, video_info = summarize_youtube(
    url,
    output_language
)

            st.success(
    f"Summary generated successfully! "
    f"Language: {language} | "
    f"Processed {total_chunks} chunks."
      )
            st.markdown("## 📺 YouTube Video")

            st.image(
              video_info["thumbnail"],
              use_container_width=True
            )

            st.subheader(video_info["title"])

            st.caption(
            f"Channel: {video_info['author']}"
           )
            st.markdown("## 📋 YouTube Summary")
             
            st.markdown(result)
            st.download_button(
             label="📄 Download TXT",
             data=result,
             file_name="youtube_summary.txt",
              mime="text/plain"
            )
            st.download_button(
             label="📕 Download PDF",
             data=create_pdf(result, video_info),
             file_name="youtube_summary.pdf",
             mime="application/pdf"
)

        except Exception as e:

            st.error(
                f"Something went wrong:\n\n{str(e)}"
            )