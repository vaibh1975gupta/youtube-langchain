import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# OpenRouter LLM
model = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.3,
)


# Summary prompt
# Prompt for individual chunks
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


# Prompt for final summary
final_prompt = ChatPromptTemplate.from_template(
    """
    You are an expert YouTube video summarizer.

    Combine the following section summaries into one final summary.

    Section summaries:
    {summaries}

    Create the final output with:

    1. Main Topic
    2. Key Points
    3. Important Insights
    4. Final Takeaway

    Remove repetition and keep the information clear and concise.
    """
)

# LangChain LCEL chain
chunk_chain = chunk_prompt | model | StrOutputParser()

final_chain = final_prompt | model | StrOutputParser()


# YouTube URL
url = input("Enter YouTube URL: ")


# Load transcript
loader = YoutubeLoader.from_youtube_url(
    url,
    add_video_info=False,
    language=["hi", "en"]
)

documents = loader.load()


# Combine transcript
transcript = "\n\n".join(
    document.page_content
    for document in documents
)

# Split transcript into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=4000,
    chunk_overlap=200
)

chunks = splitter.split_text(transcript)

print(f"Total chunks: {len(chunks)}")

# Summarize each chunk
chunk_summaries = []

for i, chunk in enumerate(chunks, start=1):
    print(f"Summarizing chunk {i}/{len(chunks)}...")

    summary = chunk_chain.invoke({
        "transcript": chunk
    })

    chunk_summaries.append(summary)


# Combine summaries
summaries = "\n\n".join(
    f"Section {i}:\n{summary}"
    for i, summary in enumerate(chunk_summaries, start=1)
)
# Run LangChain
result = final_chain.invoke({
    "summaries": summaries
})


print("\n===== YOUTUBE SUMMARY =====\n")
print(result)