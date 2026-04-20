import os, faiss, numpy as np
from sentence_transformers import SentenceTransformer
from utils import init_db, needs_processing

DATA_DIR = "data"
INDEX_PATH = "index.faiss"

def load_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".md":
        return open(path, encoding="utf-8").read()
    elif ext == ".docx":
        from docx import Document
        return "\n".join([p.text for p in Document(path).paragraphs])
    elif ext in [".xls", ".xlsx"]:
        import openpyxl
        wb = openpyxl.load_workbook(path)
        return "\n".join([cell.value for sheet in wb for row in sheet for cell in row if cell.value])
    elif ext == ".msg":
        import extract_msg
        msg = extract_msg.Message(path)
        return msg.body
    elif ext in [".jpg", ".png"]:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path))
    else:
        return ""

def chunk_text(text, size=512):
    words = text.split()
    for i in range(0, len(words), size):
        yield " ".join(words[i:i+size])

def main():
    init_db()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = []
    chunks = []

    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            path = os.path.join(root, f)
            if needs_processing(path):
                text = load_text(path)
                for chunk in chunk_text(text):
                    chunks.append(chunk)
                    embeddings.append(model.encode(chunk))

    if embeddings:
        emb_array = np.array(embeddings)
        index = faiss.IndexFlatL2(emb_array.shape[1])
        if os.path.exists(INDEX_PATH):
            index = faiss.read_index(INDEX_PATH)
        index.add(emb_array)
        faiss.write_index(index, INDEX_PATH)

if __name__ == "__main__":
    main()
