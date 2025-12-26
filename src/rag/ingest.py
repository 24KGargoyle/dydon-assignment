from PyPDF2 import PdfReader


def load_and_chunk_pdf(pdf_path, chunk_size=500, overlap=100):
    """
    Load a PDF and split it into overlapping text chunks.
    """
    reader = PdfReader(pdf_path)
    chunks = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text:
            continue

        words = text.split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "source": pdf_path,
                "page": page_num + 1
            })

            start = end - overlap

    return chunks


