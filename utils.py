import hashlib, os, sqlite3

DB_PATH = "files.db"

def init_db():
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
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def needs_processing(path):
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
