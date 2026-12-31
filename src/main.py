from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from inference.dino_detector import Detector
from inference.sam_segmentor import Segmentor
from src.config import dino_args, sam_args
from src.routes import detect, segment, track
from src.state import cleanup_temp_files, models

BASE_DIR = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["segmentor"] = Segmentor(sam_args)
    models["detector"] = Detector(dino_args)
    # NOTE: DeAOT tracker is intentionally NOT loaded here.
    yield
    cleanup_temp_files(include_input=True)
    models.clear()


app = FastAPI(title="SAM + GroundingDINO + DeAOT Research API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detect.router)
app.include_router(segment.router)
app.include_router(track.router)


@app.get("/")
def serve_html():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def serve_css():
    return FileResponse(BASE_DIR / "style.css")


@app.get("/app.js")
def serve_js():
    return FileResponse(BASE_DIR / "app.js")