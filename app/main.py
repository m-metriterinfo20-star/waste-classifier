import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from app import inference

app = FastAPI(title="Waste Classifier")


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
