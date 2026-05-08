import os
import pdfplumber 
from nltk.tokenize import sent_tokenize 

def load_text_file(path):
    """
    Reads a .txt file and returns its content as a string. 
    Encoding errors are ignored to avoid crashes.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_pdf(path):
    """
    Extracts text from all pages of a PDF file using pdfplumber.
    Each page's text is appended and returned as one string.
    """
    text = []

    with pdfplumber.open(path) as pdf:
        for p_no, p in enumerate(pdf.pages, start=1):
            t = p.extract_text()
            if t: 
                text.append(t)

    return "\n".join(text)

def load_documents(doc_dir="data"):
    """
    Loads all supported documents from a directory.
    Supported formats:
    - .pdf
    - .txt

    Returns:
    [
        {"id": "filename.pdf", "text": "..."},
        {"id": "notes.txt", "text": "..."}
    ]
    """
    docs = []

    if not os.path.exists(doc_dir):
        return docs

    for fname in sorted(os.listdir(doc_dir)):
        path = os.path.join(doc_dir, fname)
        if fname.lower().endswith(".pdf"):
            t = load_pdf(path)

        elif fname.lower().endswith(".txt"):
            t = load_text_file(path)

        else:

            continue


        docs.append({
            "id": fname,
            "text": t
        })

    return docs

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50):
    """
    Splits long text into chunks using sentence boundaries.
    Parameters:
    - chunk_size: approx number of words per chunk
    - overlap: number of overlapping words between chunks

    Why overlap?
    - Prevents loss of context between chunks

    Returns:
    [
        "chunk 1 text ...",
        "chunk 2 text ...",
        ...
    ]
    """

    sents = sent_tokenize(text)

    chunks = []
    cur = []       
    cur_len = 0     

    for s in sents:
        cur.append(s)
        cur_len += len(s.split())

        if cur_len >= chunk_size:
            chunks.append(" ".join(cur))

            if overlap > 0:
                ov = []
                ov_len = 0

                while cur and ov_len < overlap:
                    last = cur.pop()
                    ov.insert(0, last)
                    ov_len += len(last.split())

                cur = ov
                cur_len = ov_len
            else:
                cur = []
                cur_len = 0

    if cur:
        chunks.append(" ".join(cur))

    return chunks
