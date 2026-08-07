from fastapi import FastAPI, Request, HTTPException

app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "ok"}