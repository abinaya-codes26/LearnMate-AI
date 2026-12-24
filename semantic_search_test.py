from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


PROJECT_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = PROJECT_DIR / "models" / "tokenizer.json"
MODEL_PATH = PROJECT_DIR / "models" / "model.onnx"
MAX_SEQUENCE_LENGTH = 128


def load_tokenizer():
    """Load the tokenizer and configure padding and truncation."""
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE_LENGTH)
    tokenizer.enable_padding(length=MAX_SEQUENCE_LENGTH)
    return tokenizer


def create_model_inputs(tokenizer, texts, session):
    """Tokenize texts and map tensors to the ONNX session's input names."""
    encodings = tokenizer.encode_batch(texts)

    tensors_by_name = {
        "input_ids": np.asarray(
            [encoding.ids for encoding in encodings], dtype=np.int64
        ),
        "attention_mask": np.asarray(
            [encoding.attention_mask for encoding in encodings],
            dtype=np.int64,
        ),
        "token_type_ids": np.asarray(
            [encoding.type_ids for encoding in encodings], dtype=np.int64
        ),
    }

    session_input_names = {input_meta.name for input_meta in session.get_inputs()}
    missing_inputs = set(tensors_by_name) - session_input_names
    if missing_inputs:
        raise RuntimeError(
            "The ONNX model is missing expected inputs: "
            + ", ".join(sorted(missing_inputs))
        )

    # Use the session metadata so the feed dictionary follows the model's names.
    return {
        input_meta.name: tensors_by_name[input_meta.name]
        for input_meta in session.get_inputs()
    }


def generate_embeddings(tokenizer, session, texts):
    """Generate sentence embeddings using the model's sentence_embedding output."""
    model_inputs = create_model_inputs(tokenizer, texts, session)

    output_names = {output_meta.name for output_meta in session.get_outputs()}
    if "sentence_embedding" not in output_names:
        raise RuntimeError(
            "The ONNX model does not expose a sentence_embedding output."
        )

    output = session.run(["sentence_embedding"], model_inputs)[0]
    embeddings = np.asarray(output, dtype=np.float32)
    if embeddings.shape != (len(texts), 384):
        raise RuntimeError(
            f"Expected embeddings with shape ({len(texts)}, 384), "
            f"but got {embeddings.shape}."
        )
    return embeddings


def cosine_similarity(question_embedding, chunk_embedding):
    """Calculate cosine similarity between two vectors."""
    denominator = np.linalg.norm(question_embedding) * np.linalg.norm(
        chunk_embedding
    )
    if denominator == 0:
        return 0.0
    return float(np.dot(question_embedding, chunk_embedding) / denominator)


def main():
    chunks = [
        "Sensors collect temperature and pressure measurements.",
        "Replay attacks happen when attackers resend previously captured messages.",
        "HMAC verifies message authenticity and integrity.",
    ]
    question = "How can a system detect replay attacks?"

    tokenizer = load_tokenizer()

    # Run the model only on the CPU, as requested for this standalone test.
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    # Generate all chunk embeddings and the question embedding in one inference.
    all_embeddings = generate_embeddings(
        tokenizer,
        session,
        chunks + [question],
    )
    chunk_embeddings = all_embeddings[: len(chunks)]
    question_embedding = all_embeddings[len(chunks)]

    similarities = [
        cosine_similarity(question_embedding, chunk_embedding)
        for chunk_embedding in chunk_embeddings
    ]

    print("Cosine similarity scores:")
    for chunk, similarity in zip(chunks, similarities):
        print(f"{similarity:.6f}  {chunk}")

    best_index = int(np.argmax(similarities))
    print("\nMost relevant chunk:")
    print(chunks[best_index])


if __name__ == "__main__":
    main()
