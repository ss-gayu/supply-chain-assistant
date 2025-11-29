from fastapi import FastAPI
from backend.rag_engine import answer_query
app = FastAPI(title='Supply Chain Assistant')

@app.get('/ask')
async def ask(q: str):
    return {'answer': answer_query(q)}
