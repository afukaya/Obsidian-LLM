docker model run -d --name qwen3-4b -p 8000:8000 ai/qwen3:4B-UD-Q8_K_XL
docker build -t rag-env .
docker run -v ./data:/app/data rag-env
python chat_ui.py
