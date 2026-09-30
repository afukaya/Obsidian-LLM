import logging
import os
import zipfile
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from utils import init_db, mark_processed, needs_processing

try:
    import defusedxml
    defusedxml.defuse_stdlib()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DATA_DIR = "data"
INDEX_PATH = "index.faiss"
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_UNCOMPRESSED_ZIP_SIZE = 100 * 1024 * 1024  # 100 MB
MAX_ZIP_RATIO = 100
MAX_IMAGE_PIXELS = 25_000_000


def is_safe_file(base_dir, path):
    """
    Verifica se o arquivo é seguro para leitura (não é symlink, está dentro de base_dir
    e respeita o limite máximo de tamanho).
    """
    if os.path.islink(path) or not os.path.isfile(path):
        logging.warning("Arquivo ignorado (symlink ou inválido): %s", path)
        return False

    real_base = os.path.realpath(base_dir)
    real_path = os.path.realpath(path)
    if os.path.commonpath([real_base, real_path]) != real_base:
        logging.warning("Tentativa de Path Traversal bloqueada: %s", path)
        return False

    file_size = os.path.getsize(real_path)
    if file_size > MAX_FILE_SIZE_BYTES:
        logging.warning("Arquivo excede o tamanho máximo permitido (%d bytes): %s", file_size, path)
        return False

    return True


def validate_zip_archive(path):
    """
    Inspeciona arquivos baseados em ZIP (.docx, .xlsx) para mitigar ataques de Zip Bomb.
    """
    with zipfile.ZipFile(path, "r") as zf:
        total_uncompressed = 0
        for info in zf.infolist():
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_UNCOMPRESSED_ZIP_SIZE:
                raise ValueError(f"Possível Zip Bomb detectada (tamanho descompactado excessivo): {path}")
            if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ZIP_RATIO:
                raise ValueError(f"Possível Zip Bomb detectada (taxa de compressão suspeita): {path}")


def load_text(path):
    """
    Carrega e extrai o conteúdo de texto de um arquivo com base em sua extensão.
    
    Suporta arquivos .md, .docx, .xlsx, .msg e arquivos de imagem (.jpg, .png) via OCR.
    
    Args:
        path (str): O caminho para o arquivo a ser carregado.
        
    Returns:
        str: O conteúdo de texto extraído do arquivo.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".md":
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(MAX_FILE_SIZE_BYTES)
    elif ext == ".docx":
        validate_zip_archive(path)
        from docx import Document
        doc = Document(path)
        return "\n".join([p.text for p in doc.paragraphs if p.text])
    elif ext == ".xlsx":
        validate_zip_archive(path)
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            lines = []
            for sheet in wb.worksheets:
                for row in sheet.iter_rows(values_only=True):
                    for cell_value in row:
                        if cell_value is not None:
                            lines.append(str(cell_value))
            return "\n".join(lines)
        finally:
            wb.close()
    elif ext == ".msg":
        import extract_msg
        msg = extract_msg.Message(path)
        try:
            return msg.body or ""
        finally:
            msg.close()
    elif ext in [".jpg", ".png"]:
        import pytesseract
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        with Image.open(path) as img:
            return pytesseract.image_to_string(img)
    else:
        return ""


def chunk_text(text, size=512):
    """
    Divide um texto longo em pedaços (chunks) menores baseados no número de palavras.
    
    Args:
        text (str): O texto completo a ser dividido.
        size (int): O número máximo de palavras por pedaço. Padrão é 512.
        
    Yields:
        str: Um pedaço do texto original.
    """
    words = text.split()
    for i in range(0, len(words), size):
        yield " ".join(words[i:i+size])


def main():
    """
    Função principal de pré-processamento.
    
    Inicializa o banco de dados, percorre a pasta de dados, extrai texto dos arquivos,
    gera embeddings e atualiza o índice vetorial FAISS.
    """
    init_db()
    if not os.path.isdir(DATA_DIR):
        logging.info("Diretório de dados '%s' não encontrado.", DATA_DIR)
        return

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = []
    chunks = []

    for root, dirs, files in os.walk(DATA_DIR, followlinks=False):
        # Remove diretórios que sejam links simbólicos
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]

        for f in files:
            path = os.path.join(root, f)
            if not is_safe_file(DATA_DIR, path):
                continue

            try:
                if needs_processing(path, commit=False):
                    text = load_text(path)
                    for chunk in chunk_text(text):
                        chunks.append(chunk)
                        embeddings.append(model.encode(chunk))
                    mark_processed(path)
            except Exception as exc:
                logging.error("Falha ao processar arquivo '%s': %s", path, exc)

    if embeddings:
        emb_array = np.array(embeddings, dtype=np.float32)
        index = faiss.IndexFlatL2(emb_array.shape[1])
        if os.path.exists(INDEX_PATH):
            if os.path.islink(INDEX_PATH):
                raise ValueError("O caminho do índice FAISS não pode ser um link simbólico.")
            index = faiss.read_index(INDEX_PATH)
        index.add(emb_array)
        faiss.write_index(index, INDEX_PATH)


if __name__ == "__main__":
    main()

