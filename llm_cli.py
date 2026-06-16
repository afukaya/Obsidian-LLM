import os
import time
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# Carrega variáveis de ambiente (.env)
load_dotenv()

class ObsidianAgent:
    """
    Agente de IA para interação com o Obsidian via RAG (Retrieval-Augmented Generation).
    
    Esta classe gerencia a conexão com o modelo local Ollama, a base de dados vetorial Chroma
    e mantém o histórico da conversação.
    """
    def __init__(self):
        """
        Inicializa o Agente Obsidian configurando o LLM, Embeddings, 
        Banco de Dados Vetorial e Memória.
        """
        # Configuração do modelo local (Ollama)
        self.model_name = "llama3.1:8b"
        self.base_url = "http://ollama:11434"
        
        # Inicializa o LLM otimizado para o seu hardware
        self.llm = ChatOllama(
            model=self.model_name,
            base_url=self.base_url,
            temperature=0.4,
            num_ctx=4096 # Contexto de 4k para poupar RAM
        )
        
        # Inicializa Embeddings (Processamento do Obsidian)
        self.embeddings = OllamaEmbeddings(
            model=self.model_name,
            base_url=self.base_url
        )
        
        # Conecta ao banco de dados vetorial (Memória de Longo Prazo)
        self.vector_db = Chroma(
            persist_directory="./data/chroma",
            embedding_function=self.embeddings,
            collection_name="obsidian_vault"
        )
        
        # Configura a Memória de Curto Prazo (Contexto da conversa)
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Cria a cadeia de conversação com busca (RAG)
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.vector_db.as_retriever(search_kwargs={"k": 3}),
            memory=self.memory
        )

    def interactive_chat(self):
        """
        Inicia um loop de chat interativo no terminal.
        
        Permite ao usuário fazer perguntas, limpar a memória da conversa ou sair do agente.
        """
        print(f"\n{'='*50}")
        print(f"🤖 AGENTE OBSIDIAN (BASB) - MODO LOCAL")
        print(f"Hardware: Ryzen 5 5500U | Modelo: {self.model_name}")
        print(f"{'='*50}")
        print("Digite 'sair' para encerrar ou 'limpar' para resetar a memória.")

        while True:
            try:
                user_input = input("\n>> Você: ").strip()

                if user_input.lower() in ['sair', 'exit', 'quit']:
                    print("Encerrando agente... Até logo!")
                    break
                
                if user_input.lower() == 'limpar':
                    self.memory.clear()
                    print("✨ Memória da conversa limpa.")
                    continue

                if not user_input:
                    continue

                print("🧠 Pensando...", end="\r")
                start_time = time.time()
                
                # Executa a busca e gera a resposta
                response = self.chain.invoke({"question": user_input})
                
                duration = time.time() - start_time
                print(f"✅ Resposta gerada em {duration:.2f}s")
                print(f"\n🤖 Agente: {response['answer']}")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Erro: {e}")

if __name__ == "__main__":
    agent = ObsidianAgent()
    agent.interactive_chat()