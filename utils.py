import contextlib
import hashlib
import os
import sqlite3

DB_PATH = "files.db"


def init_db():
    """
    Inicializa o banco de dados SQLite para rastreamento de arquivos.
    
    Cria a tabela 'files' se ela ainda não existir, armazenando o caminho,
    o hash do conteúdo e a data de última modificação.
    """
    with contextlib.closing(sqlite3.connect(DB_PATH, timeout=10)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                hash TEXT,
                modified TIMESTAMP
            )""")


def file_hash(path):
    """
    Calcula o hash SHA-256 de um arquivo para detectar alterações no conteúdo.
    
    Args:
        path (str): O caminho do arquivo.
        
    Returns:
        str: O hash hexadecimal resultante.
    """
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError(f"Caminho inválido ou link simbólico não permitido: {path}")

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def mark_processed(path, h=None, mtime=None):
    """
    Registra ou atualiza o arquivo no banco de dados como processado.

    Args:
        path (str): O caminho do arquivo processado.
        h (str, optional): O hash SHA-256 calculado. Se omitido, será recalculado.
        mtime (float, optional): O timestamp de modificação. Se omitido, será lido do arquivo.
    """
    if h is None:
        h = file_hash(path)
    if mtime is None:
        mtime = os.path.getmtime(path)

    with contextlib.closing(sqlite3.connect(DB_PATH, timeout=10)) as conn, conn:
        conn.execute(
            "REPLACE INTO files (path, hash, modified) VALUES (?, ?, ?)",
            (path, h, mtime),
        )


def needs_processing(path, commit=True):
    """
    Verifica se um arquivo precisa ser reprocessado (se é novo ou foi alterado).
    
    Compara o hash atual e a data de modificação com os registros no banco de dados SQLite.
    Se houver mudanças, atualiza o banco de dados (quando commit=True) e retorna True.
    
    Args:
        path (str): O caminho do arquivo a ser verificado.
        commit (bool): Se True, atualiza imediatamente o registro no banco.
                       Se False, apenas verifica sem gravar (evitando TOCTOU).
        
    Returns:
        bool: True se o arquivo precisa de processamento, False caso contrário.
    """
    h = file_hash(path)
    mtime = os.path.getmtime(path)

    with contextlib.closing(sqlite3.connect(DB_PATH, timeout=10)) as conn:
        c = conn.cursor()
        c.execute("SELECT hash, modified FROM files WHERE path=?", (path,))
        row = c.fetchone()
        if not row or row[0] != h or row[1] != mtime:
            if commit:
                with conn:
                    conn.execute(
                        "REPLACE INTO files (path, hash, modified) VALUES (?, ?, ?)",
                        (path, h, mtime),
                    )
            return True
    return False

