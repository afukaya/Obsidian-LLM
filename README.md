# Obsidian-LLM Agent (BASB)

Este projeto transforma sua base de conhecimento do **Obsidian** (e outros documentos) em um assistente de IA totalmente local e privado. Utilizando técnicas de **RAG (Retrieval-Augmented Generation)**, o agente responde perguntas baseando-se exclusivamente nos seus próprios arquivos.

---

## Funcionalidades

- **Privacidade Total:** Processamento local via Ollama. Seus dados nunca saem da sua máquina.
- **Multiformato:** Suporte para indexação de:
  - Markdown (`.md`)
  - Word (`.docx`)
  - Excel (`.xlsx`, `.xls`)
  - E-mails do Outlook (`.msg`)
  - Imagens (`.jpg`, `.png`) via OCR (Tesseract)
- **Busca Semântica:** Utiliza FAISS e ChromaDB para encontrar o contexto exato antes de responder.
- **Duas Interfaces:**
  - **CLI:** Interface de linha de comando simples e direta.
  - **TUI (Textual UI):** Interface visual moderna dentro do terminal.
- **Otimizado:** Configurado para rodar em hardware doméstico.

---

## Pré-requisitos

1.  **Ollama:** [Baixe e instale o Ollama](https://ollama.com/).
    - Certifique-se de baixar o modelo: `ollama pull llama3.1:8b`
2.  **Tesseract OCR:** Necessário para leitura de imagens.
    - [Instalação do Tesseract](https://github.com/tesseract-ocr/tesseract)
3.  **Python 3.10+**

---

## Instalação

1.  Clone o repositório:
    ```bash
    git clone https://github.com/seu-usuario/obsidian-llm.git
    cd obsidian-llm
    ```

2.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```

3.  Configure o arquivo `.env` (se necessário):
    Crie um arquivo `.env` na raiz para variáveis de ambiente como URLs do Ollama ou caminhos específicos.

---

## Como Usar

### 1. Preparação dos Dados
Coloque seus arquivos (notas do Obsidian, documentos, etc.) na pasta `data/`.

### 2. Indexação (Pré-processamento)
Antes de conversar, você precisa processar os arquivos para criar o banco de dados vetorial:
```bash
python preprocess.py
```

### 3. Iniciar o Chat

**Via CLI (Simples):**
```bash
python llm_cli.py
```

**Via TUI (Interface Visual):**
```bash
python chat_ui.py
```

---

## Arquitetura

```mermaid
graph TD
    A[Arquivos de Dados] --> B(preprocess.py)
    B --> C{Extração de Texto}
    C -->|.md, .docx, .xlsx| D[Texto Puro]
    C -->|.jpg, .png| E[OCR - Tesseract]
    E --> D
    D --> F[Chunking]
    F --> G[Sentence Transformers]
    G --> H[(FAISS / ChromaDB)]
    
    I[Usuário] --> J{Interface}
    J -->|CLI| K(llm_cli.py)
    J -->|TUI| L(chat_ui.py)
    
    K & L --> M[Busca Semântica]
    M --> H
    H -->|Contexto| N[Prompt Augmentation]
    N --> O[Ollama - Llama 3.1]
    O -->|Resposta| J
```

- **LLM:** Llama 3.1 (8B) via Ollama.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector Stores:** FAISS (para a TUI) e ChromaDB (para a CLI).
- **Orquestração:** LangChain (no `llm_cli.py`) e Textual (no `chat_ui.py`).

---

## Notas Técnicas
- O projeto está configurado para o modelo `llama3.1:8b`. Caso use outro modelo, altere nos arquivos `llm_cli.py`.
- O banco de dados vetorial é persistido em `./data/chroma` e `index.faiss`.