import csv
import json
import os
import time
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms

ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
LOGS_DIR = os.getenv("LOGS_DIR", "logs")
THRESHOLD = 0.6
LOG_FIELDS = ["timestamp", "label", "confidence", "latency_ms",
              "brightness", "sharpness", "width", "height"]


def _build(n_classes):
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.last_channel, n_classes))
    return m


@lru_cache(maxsize=1)
def load():
    with open(f"{ARTIFACTS_DIR}/metadata.json") as f:
        meta = json.load(f)
    model = _build(len(meta["classes"]))
    model.load_state_dict(torch.load(f"{ARTIFACTS_DIR}/model.pth", map_location="cpu"))
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((meta["img_size"], meta["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])
    with torch.no_grad():                      # Warm-up
        model(torch.zeros(1, 3, meta["img_size"], meta["img_size"]))
    return model, meta, tf


def image_stats(img):
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    return {
        "brightness": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "width": img.width,
        "height": img.height,
    }


def log_prediction(row):
    os.makedirs(LOGS_DIR, exist_ok=True)
    path = f"{LOGS_DIR}/predictions.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def predict(img):
    model, meta, tf = load()
    start = time.perf_counter()
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(0)
    latency = (time.perf_counter() - start) * 1000

    conf = float(conf)
    label = meta["classes"][int(idx)] if conf >= THRESHOLD else "uncertain"

    log_prediction({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "confidence": round(conf, 4),
        "latency_ms": round(latency, 1),
        **image_stats(img),
    })
    return {"label": label, "confidence": round(conf, 3), "latency_ms": round(latency, 1)}
