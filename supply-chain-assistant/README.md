# Intelligent Supply Chain Assistant (RAG)

Includes a FastAPI endpoint /ask?q=... and a simple ingest that creates an in-memory FAISS index if dependencies are installed.



Replace OPENAI_API_KEY in environment or .env with your OpenAI key to use real LLM calls.
Mock responses will be used if no key is provided.