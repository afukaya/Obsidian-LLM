import hashlib, os, sqlite3

DB_PATH = "files.db"

def init_db():
    """
    Inicializa o banco de dados SQLite para rastreamento de arquivos.
    
    Cria a tabela 'files' se ela ainda não existir, armazenando o caminho,
    o hash do conteúdo e a data de última modificação.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS files (
        path TEXT PRIMARY KEY,
        hash TEXT,
        modified TIMESTAMP
    )""")
    conn.commit()
    conn.close()

def file_hash(path):
    """
    Calcula o hash SHA-256 de um arquivo para detectar alterações no conteúdo.
    
    Args:
        path (str): O caminho do arquivo.
        
    Returns:
        str: O hash hexadecimal resultante.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def needs_processing(path):
    """
    Verifica se um arquivo precisa ser reprocessado (se é novo ou foi alterado).
    
    Compara o hash atual e a data de modificação com os registros no banco de dados SQLite.
    Se houver mudanças, atualiza o banco de dados e retorna True.
    
    Args:
        path (str): O caminho do arquivo a ser verificado.
        
    Returns:
        bool: True se o arquivo precisa de processamento, False caso contrário.
    """
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    h = file_hash(path)
    mtime = os.path.getmtime(path)
    c.execute("SELECT hash, modified FROM files WHERE path=?", (path,))
    row = c.fetchone()
    if not row or row[0] != h or row[1] != mtime:
        c.execute("REPLACE INTO files (path, hash, modified) VALUES (?, ?, ?)", (path, h, mtime))
        conn.commit()
        conn.close()
        return True
    conn.close()
    return False
