from textual.app import App, ComposeResult
from textual.widgets import Input, TextLog
import faiss, numpy as np, requests
from sentence_transformers import SentenceTransformer

INDEX_PATH = "index.faiss"

class ChatApp(App):
    """
    Aplicação TUI (Terminal User Interface) para o chat do Obsidian-LLM.
    
    Utiliza a biblioteca Textual para criar uma interface interativa no terminal,
    permitindo consultas à base de conhecimento indexada.
    """
    CSS_PATH = None

    def compose(self) -> ComposeResult:
        """
        Define os widgets da interface.
        
        Yields:
            ComposeResult: O log de texto e o campo de entrada de dados.
        """
        yield TextLog()
        yield Input(placeholder="Digite sua pergunta...")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """
        Trata o evento de submissão do campo de entrada.
        
        Args:
            event (Input.Submitted): O evento contendo o valor digitado.
        """
        query = event.value
        self.query_model(query)

    def query_model(self, query):
        """
        Realiza a consulta ao modelo de linguagem usando busca semântica FAISS.
        
        Args:
            query (str): A pergunta feita pelo usuário.
        """
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        index = faiss.read_index(INDEX_PATH)
        query_emb = model.encode([query])
        D, I = index.search(np.array(query_emb), k=5)
        context = [str(i) for i in I[0]]

        prompt = f"Base de conhecimento:\n{context}\n\nPergunta: {query}\nResposta:"
        response = requests.post("http://localhost:8000/generate",
                                 json={"prompt": prompt, "max_length": 512})
        answer = response.json().get("text", "")
        self.query_one(TextLog).write(f"> Pergunta: {query}\n{answer}\n")

if __name__ == "__main__":
    ChatApp().run()
