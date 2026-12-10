
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app import inference

app = FastAPI(title="Waste Classifier")

# Allow the frontend to communicate with the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    try:
        inference.load()
        loaded = True
    except Exception:
        loaded = False
    return {"status": "ok", "model_loaded": loaded}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid image file")
    return inference.predict(img)
