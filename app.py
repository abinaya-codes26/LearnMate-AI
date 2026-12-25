
from io import BytesIO
from collections import Counter
from pathlib import Path
import os
import re

import numpy as np
import onnxruntime as ort
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from tokenizers import Tokenizer
from pypdf import PdfReader
from pypdf.errors import PdfReadError


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.6-flash"
TOKENIZER_PATH = PROJECT_DIR / "models" / "tokenizer.json"
MODEL_PATH = PROJECT_DIR / "models" / "model.onnx"
MAX_SEQUENCE_LENGTH = 128
MIN_CHUNK_LENGTH = 120
TARGET_CHUNK_LENGTH = 600
MAX_CHUNK_LENGTH = 1000
MINIMUM_RELEVANCE_SCORE = 0.45
IMPORTANT_WORD_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "have",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}
SECTION_HEADINGS = ("existing gap", "research gap")


def extract_text_from_pdf(uploaded_pdf):
    """Read all pages in an uploaded PDF and return their text."""
    pdf_bytes = BytesIO(uploaded_pdf.getvalue())
    pdf_reader = PdfReader(pdf_bytes)

    page_texts = []
    for page in pdf_reader.pages:
        text = page.extract_text()
        if text:
            page_texts.append(text)

    return "\n\f\n".join(page_texts)


def clean_pdf_text(text):
    """Clean PDF text without changing its meaning."""
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")
    pages = normalized_text.split("\f")

    cleaned_pages = []
    first_lines = []
    last_lines = []

    for page in pages:
        lines = []
        for line in page.split("\n"):
            cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
            lines.append(cleaned_line)

        while lines and lines[0] == "":
            lines.pop(0)
        while lines and lines[-1] == "":
            lines.pop()

        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])

        cleaned_pages.append(lines)

    # Remove a line only when it appears at the start or end of at least
    # half of the pages and is short enough to be a header or footer.
    minimum_repeated_pages = max(2, len(cleaned_pages) // 2)
    first_line_counts = Counter(first_lines)
    last_line_counts = Counter(last_lines)

    repeated_headers = {
        line
        for line, count in first_line_counts.items()
        if count >= minimum_repeated_pages and len(line) <= 100
    }
    repeated_footers = {
        line
        for line, count in last_line_counts.items()
        if count >= minimum_repeated_pages and len(line) <= 100
    }

    final_pages = []
    for lines in cleaned_pages:
        if lines and lines[0] in repeated_headers:
            lines.pop(0)
        if lines and lines[-1] in repeated_footers:
            lines.pop()

        page_text = "\n".join(lines)
        page_text = re.sub(r"\n{3,}", "\n\n", page_text)
        final_pages.append(page_text.strip())

    return "\n\n".join(final_pages).strip()


def split_study_text(study_text):
    """Split study text into meaningful chunks of moderate length."""
    if not study_text or not study_text.strip():
        return []

    normalized_text = study_text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n+", normalized_text)

    text_units = []
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        paragraph = " ".join(lines)
        if paragraph:
            text_units.extend(
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
                if sentence.strip()
            )

    chunks = []
    current_chunk = ""
    for unit in text_units:
        heading_match = re.search(
            r"(?i)\b(?:existing gaps|research gaps)\b",
            unit,
        )
        if heading_match:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            current_chunk = unit
            heading_remainder = unit[heading_match.end():].strip(" :.-")
            if heading_remainder:
                chunks.append(current_chunk)
                current_chunk = ""
            continue

        if len(unit) > MAX_CHUNK_LENGTH:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            words = unit.split()
            piece = ""
            for word in words:
                candidate = f"{piece} {word}".strip()
                if piece and len(candidate) > MAX_CHUNK_LENGTH:
                    chunks.append(piece)
                    piece = word
                else:
                    piece = candidate
            if piece:
                current_chunk = piece
            continue

        candidate = f"{current_chunk} {unit}".strip()
        if current_chunk and len(candidate) > TARGET_CHUNK_LENGTH:
            chunks.append(current_chunk)
            current_chunk = unit
        else:
            current_chunk = candidate

    if current_chunk:
        chunks.append(current_chunk)

    # Merge a short trailing chunk into the previous chunk when possible.
    if (
        len(chunks) > 1
        and len(chunks[-1]) < MIN_CHUNK_LENGTH
        and len(chunks[-2]) + len(chunks[-1]) + 1 <= MAX_CHUNK_LENGTH
    ):
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()

    return chunks


@st.cache_resource
def load_semantic_resources():
    """Load and reuse the tokenizer and ONNX session."""
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
    tokenizer.enable_padding(length=MAX_SEQUENCE_LENGTH)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def create_model_inputs(tokenizer, texts, session):
    """Tokenize texts and map tensors to the ONNX session's input names."""
    encodings = tokenizer.encode_batch(texts)
    tensors_by_name = {
        "input_ids": np.asarray(
            [encoding.ids for encoding in encodings],
            dtype=np.int64,
        ),
        "attention_mask": np.asarray(
            [encoding.attention_mask for encoding in encodings],
            dtype=np.int64,
        ),
        "token_type_ids": np.asarray(
            [encoding.type_ids for encoding in encodings],
            dtype=np.int64,
        ),
    }

    session_input_names = {
        input_meta.name for input_meta in session.get_inputs()
    }
    missing_inputs = set(tensors_by_name) - session_input_names
    if missing_inputs:
        raise RuntimeError(
            "The ONNX model is missing expected inputs: "
            + ", ".join(sorted(missing_inputs))
        )

    return {
        input_meta.name: tensors_by_name[input_meta.name]
        for input_meta in session.get_inputs()
    }


def generate_embeddings(tokenizer, session, texts):
    """Generate sentence embeddings using the model's sentence_embedding output."""
    model_inputs = create_model_inputs(tokenizer, texts, session)
    output_names = {
        output_meta.name for output_meta in session.get_outputs()
    }
    if "sentence_embedding" not in output_names:
        raise RuntimeError(
            "The ONNX model does not expose a sentence_embedding output."
        )

    output = session.run(["sentence_embedding"], model_inputs)[0]
    embeddings = np.asarray(output, dtype=np.float32)
    expected_shape = (len(texts), 384)
    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"Expected embeddings with shape {expected_shape}, "
            f"but got {embeddings.shape}."
        )
    return embeddings


@st.cache_data
def get_document_embeddings(study_text):
    """Chunk a document and cache its embeddings."""
    chunks = split_study_text(study_text)
    if not chunks:
        return [], np.empty((0, 384), dtype=np.float32)

    tokenizer, session = load_semantic_resources()
    embeddings = generate_embeddings(tokenizer, session, chunks)
    return chunks, embeddings


def cosine_similarity(question_embedding, chunk_embedding):
    """Calculate cosine similarity between two vectors."""
    denominator = np.linalg.norm(question_embedding) * np.linalg.norm(
        chunk_embedding
    )
    if denominator == 0:
        return 0.0
    return float(np.dot(question_embedding, chunk_embedding) / denominator)


def keyword_relevance(question, chunk):
    """Return lightweight keyword relevance with special section-heading weight."""
    def normalize_words(text):
        words = re.findall(r"[a-z0-9]+", text.lower())
        normalized_words = []
        for word in words:
            if len(word) > 3 and word.endswith("s"):
                word = word[:-1]
            normalized_words.append(word)
        return normalized_words

    question_words = normalize_words(question)
    chunk_words = normalize_words(chunk)
    important_question_words = {
        word
        for word in question_words
        if len(word) >= 3 and word not in IMPORTANT_WORD_STOPWORDS
    }
    if not important_question_words:
        return 0.0

    chunk_word_set = set(chunk_words)
    matched_words = important_question_words & chunk_word_set
    normalized_question = " ".join(question_words)
    normalized_chunk = " ".join(chunk_words)
    heading_match = any(
        heading in normalized_question and heading in normalized_chunk
        for heading in SECTION_HEADINGS
    )

    if not heading_match and len(matched_words) < 2:
        return 0.0

    if heading_match:
        return 1.0
    return len(matched_words) / len(important_question_words)


def semantic_retrieve(question, chunks):
    """Return the top three chunks with sufficiently high similarity."""
    if not question or not question.strip() or not chunks:
        return []

    tokenizer, session = load_semantic_resources()
    chunk_embeddings = generate_embeddings(tokenizer, session, chunks)
    question_embedding = generate_embeddings(
        tokenizer,
        session,
        [question],
    )[0]

    scored_chunks = [
        (cosine_similarity(question_embedding, chunk_embedding), chunk)
        for chunk, chunk_embedding in zip(chunks, chunk_embeddings)
    ]
    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [
        (chunk, score)
        for score, chunk in scored_chunks[:3]
        if score >= MINIMUM_RELEVANCE_SCORE
    ]


def find_relevant_paragraphs(question, study_text):
    """Retrieve semantically relevant chunks from the study material."""
    if not question or not question.strip() or not study_text.strip():
        return []

    chunks, chunk_embeddings = get_document_embeddings(study_text)
    if not chunks:
        return []

    tokenizer, session = load_semantic_resources()
    question_embedding = generate_embeddings(
        tokenizer,
        session,
        [question],
    )[0]

    scored_chunks = [
        (
            (
                cosine_similarity(question_embedding, chunk_embedding)
                + keyword_relevance(question, chunk)
            )
            / 2,
            chunk,
        )
        for chunk, chunk_embedding in zip(chunks, chunk_embeddings)
    ]
    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    return [
        (chunk, score)
        for score, chunk in scored_chunks[:3]
        if score >= MINIMUM_RELEVANCE_SCORE
    ]


@st.cache_resource
def initialize_gemini_client(api_key):
    """Initialize the official Google Gen AI client."""
    if not api_key:
        raise ValueError("A Gemini API key is required.")
    return genai.Client(api_key=api_key)


def build_gemini_prompt(
    question,
    retrieved_chunk_texts,
    has_study_material=True,
):
    """Build a prompt for grounded or general-knowledge answers."""
    if not has_study_material:
        return (
            "You are LearnMate AI, a study assistant. Answer the student's "
            "question using your general knowledge.\n\n"
            "Label the entire answer as 'General knowledge'.\n\n"
            f"Student's question:\n{question}"
        )

    prompt = (
        "You are LearnMate AI, a study assistant. Answer the student's "
        "question using the provided study material as the primary source.\n\n"
        "Grounding rules:\n"
        "- Do not invent facts or pretend information is present.\n"
        "- If the retrieved material does not contain enough information, "
        "say clearly that it is insufficient.\n"
        "- You may add general knowledge only when it is useful, but label "
        "it clearly in a separate section headed 'Additional general "
        "knowledge' and distinguish it from the uploaded study material.\n"
        "- Never imply that additional general knowledge came from the "
        "uploaded material.\n\n"
        f"Student's question:\n{question}\n\n"
    )
    if retrieved_chunk_texts:
        chunks = "\n\n".join(
            f"[Retrieved chunk {index}]\n{chunk}"
            for index, chunk in enumerate(retrieved_chunk_texts, start=1)
        )
        return prompt + f"Retrieved study material:\n{chunks}"

    return (
        prompt
        + "No relevant information was retrieved from the uploaded study "
        "material, so the uploaded study material does not cover the "
        "question. Answer the student's question using your general "
        "knowledge. Label the entire answer as 'Additional general "
        "knowledge'. Do not claim that the answer comes from the uploaded "
        "PDF."
    )


def generate_answer(
    client,
    question,
    retrieved_chunk_texts,
    has_study_material=True,
):
    """Generate a grounded answer with the configured Gemini model."""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=build_gemini_prompt(
            question,
            retrieved_chunk_texts,
            has_study_material,
        ),
    )
    answer = response.text
    if not answer or not answer.strip():
        raise ValueError("Gemini returned no usable answer.")
    return answer.strip()


def get_answer_heading(has_study_material, relevant_chunks):
    """Return the answer heading for the current retrieval case."""
    if not has_study_material:
        return "General knowledge"
    if relevant_chunks:
        return "Generated answer"
    return "Additional general knowledge"


def redact_secrets(text):
    """Remove known API keys and common secret assignments from text."""
    redacted_text = text
    if GEMINI_API_KEY:
        redacted_text = redacted_text.replace(GEMINI_API_KEY, "[REDACTED]")
    return re.sub(
        r"(?i)(api[_-]?key|token|secret|password)(\s*[=:]\s*)[^\s,;]+",
        r"\1\2[REDACTED]",
        redacted_text,
    )


# Page configuration
st.set_page_config(
    page_title="LearnMate AI",
    page_icon="📚",
    layout="wide",
)

# Main heading and welcome message
st.title("LearnMate AI", icon=":material/menu_book:")
st.subheader("Your Personal AI Study Companion")
st.markdown(
    "Welcome! Upload a PDF or paste your study notes to get started "
    "with your personal learning companion."
)

# Study material input sections
st.header("Start learning")
st.caption("Choose one of the options below to add your study materials.")

upload_column, notes_column = st.columns(2, gap="large")
cleaned_pdf_text = ""

with upload_column:
    with st.container(border=True):
        st.subheader("Upload PDF study materials", icon=":material/upload_file:")
        st.caption("Add a PDF to keep your study materials in one place.")
        uploaded_pdf = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            label_visibility="collapsed",
        )

        if uploaded_pdf is not None:
            st.write(f"**Uploaded file:** {uploaded_pdf.name}")

            try:
                extracted_text = extract_text_from_pdf(uploaded_pdf)
            except PdfReadError:
                st.error(
                    "We couldn't read this PDF. Please upload a valid, "
                    "readable PDF file."
                )
            except OSError:
                st.error(
                    "This PDF could not be opened. Please check the file "
                    "and try uploading it again."
                )
            except ValueError:
                st.error(
                    "This PDF appears to be invalid. Please upload a "
                    "different PDF file."
                )
            else:
                if extracted_text.strip():
                    cleaned_text = clean_pdf_text(extracted_text)
                    cleaned_pdf_text = cleaned_text

                    with st.expander("Original extracted PDF text"):
                        st.text_area(
                            "Original extracted text",
                            value=extracted_text.replace("\f", "\n"),
                            height=260,
                        )

                    with st.expander("Cleaned PDF text"):
                        st.text_area(
                            "Cleaned text",
                            value=cleaned_text,
                            height=260,
                        )
                else:
                    st.warning(
                        "This PDF doesn't contain extractable text. It may "
                        "be scanned or image-only. Try uploading a text-based PDF."
                    )

with notes_column:
    with st.container(border=True):
        st.subheader("Paste your study notes", icon=":material/edit_note:")
        st.caption("Copy and paste notes from your lectures or textbooks.")
        pasted_notes = st.text_area(
            "Study notes",
            placeholder="Paste your study notes here...",
            height=220,
            label_visibility="collapsed",
        )

# Basic context-based question answering
st.header("Ask about your study material")
st.caption(
    "LearnMate AI searches your uploaded PDF and pasted notes for "
    "semantic matches, then uses Gemini to generate a grounded answer."
)

with st.form("question_form"):
    question = st.text_input(
        "Your question",
        placeholder="Example: What does the author say about photosynthesis?",
    )
    search_submitted = st.form_submit_button(
        "Generate answer",
        icon=":material/auto_awesome:",
    )

if search_submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        available_text = "\n\n".join(
            text for text in (cleaned_pdf_text, pasted_notes) if text.strip()
        )
        has_study_material = bool(available_text.strip())
        relevant_chunks = find_relevant_paragraphs(
            question,
            available_text,
        )
        retrieved_chunk_texts = [
            chunk for chunk, _ in relevant_chunks
        ]

        if not GEMINI_API_KEY:
            st.error(
                "Gemini is not configured. Add GEMINI_API_KEY to the "
                ".env file."
            )
        else:
            try:
                gemini_client = initialize_gemini_client(
                    GEMINI_API_KEY
                )
            except ValueError:
                st.error(
                    "Gemini could not be initialized. Check your API key "
                    "configuration."
                )
            else:
                try:
                    answer = generate_answer(
                        gemini_client,
                        question,
                        retrieved_chunk_texts,
                        has_study_material,
                    )
                except APIError as error:
                    st.error(
                        "Gemini could not generate an answer right now. "
                        "Please try again."
                    )
                    error_message = error.message or str(error)
                    with st.expander("Gemini error details"):
                        st.text(f"Exception type: {type(error).__name__}")
                        st.text(
                            f"Error message: "
                            f"{redact_secrets(error_message)}"
                        )
                except ValueError:
                    st.warning(
                        "Gemini returned no usable answer. Please try "
                        "again."
                    )
                else:
                    st.header(
                        get_answer_heading(
                            has_study_material,
                            relevant_chunks,
                        )
                    )
                    st.markdown(answer)

        if has_study_material:
            if relevant_chunks:
                with st.expander("Retrieved study material"):
                    for chunk, similarity in relevant_chunks:
                        st.text(chunk)
                        st.caption(f"Similarity score: {similarity:.3f}")
            else:
                with st.expander("Retrieved study material"):
                    st.caption(
                        "No relevant paragraphs were found for this question."
                    )
