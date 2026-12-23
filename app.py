
from io import BytesIO
from collections import Counter
import re

import streamlit as st
from pypdf import PdfReader
from pypdf.errors import PdfReadError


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


def get_question_keywords(question):
    """Return useful words from a student's question."""
    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "can",
        "does",
        "for",
        "how",
        "in",
        "is",
        "of",
        "on",
        "the",
        "to",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
    }
    words = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", question.lower())
    keywords = [
        word for word in words if word not in stop_words and len(word) > 1
    ]
    return list(dict.fromkeys(keywords))


def split_study_text(study_text):
    """Split study text into smaller paragraphs or sections."""
    normalized_text = study_text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n+", normalized_text)

    paragraphs = []
    for block in blocks:
        lines = [
            line.strip()
            for line in block.split("\n")
            if line.strip()
        ]
        paragraph = " ".join(lines)

        if len(paragraph) > 500:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            paragraphs.extend(
                sentence.strip() for sentence in sentences if sentence.strip()
            )
        elif paragraph:
            paragraphs.append(paragraph)

    return paragraphs


def calculate_relevance_score(paragraph, keywords):
    """Return a score based on distinct keywords and their frequency."""
    paragraph_words = re.findall(
        r"[a-z0-9]+(?:[-'][a-z0-9]+)*",
        paragraph.lower(),
    )
    word_counts = Counter(paragraph_words)
    matched_keywords = [
        keyword for keyword in keywords if word_counts[keyword] > 0
    ]

    distinct_matches = len(matched_keywords)
    total_matches = sum(word_counts[keyword] for keyword in matched_keywords)
    return distinct_matches, total_matches


def find_relevant_paragraphs(question, study_text):
    """Find the top three paragraphs with the most keyword matches."""
    keywords = get_question_keywords(question)
    if not keywords or not study_text.strip():
        return []

    scored_paragraphs = []
    seen_paragraphs = set()

    for paragraph in split_study_text(study_text):
        duplicate_key = re.sub(r"\s+", " ", paragraph.lower()).strip()
        if duplicate_key in seen_paragraphs:
            continue
        seen_paragraphs.add(duplicate_key)

        score = calculate_relevance_score(paragraph, keywords)
        if score[0] > 0:
            scored_paragraphs.append((score, paragraph))

    scored_paragraphs.sort(key=lambda item: item[0], reverse=True)
    return [paragraph for _, paragraph in scored_paragraphs[:3]]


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
    "keyword matches. It does not generate answers from general knowledge."
)

with st.form("question_form"):
    question = st.text_input(
        "Your question",
        placeholder="Example: What does the author say about photosynthesis?",
    )
    search_submitted = st.form_submit_button(
        "Find relevant information",
        icon=":material/search:",
    )

if search_submitted:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        available_text = "\n\n".join(
            text for text in (cleaned_pdf_text, pasted_notes) if text.strip()
        )
        relevant_paragraphs = find_relevant_paragraphs(
            question,
            available_text,
        )

        st.header("Relevant information from your study material")
        if relevant_paragraphs:
            for paragraph in relevant_paragraphs:
                st.text(paragraph)
                st.caption("Matched study material")
        else:
            st.info(
                "I couldn't find relevant information in your study material."
            )
