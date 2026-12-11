import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from models.schemas import AnalyzeRequest, AnalyzeResponse, TopicResult, YappingRequest
from services import embedding
from services.analyze import analyze, analyze_bilingual
from services.topic_generator import generate_topic

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines print full URLs, OpenAlex api_key included
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedding.model()  # load at startup, not on the first request
    yield


limiter = Limiter(key_func=get_remote_address)
app = FastAPI(lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# 🛡️ Konfigurasi CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost", "https://risetunik.algieba.top", "http://risetunik.algieba.top"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # the web client shows `detail` as-is, so send one message instead of FastAPI's 422 error list
    return JSONResponse(status_code=400, content={"detail": exc.errors()[0]["msg"]})


async def run_analysis(analysis):
    # mapped here, not in services: an unhandled exception would bypass CORS and reach the browser as a network error
    try:
        return await analysis
    except Exception:
        log.exception("analysis failed")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan saat menghitung kemiripan.")


@app.get("/")
@limiter.limit("2/minute")
async def root(request: Request):
    return {"message": "Hello World"}


@app.post("/analyze-topic", response_model=AnalyzeResponse)
@limiter.limit("100/minute")
async def analyze_topic(data: AnalyzeRequest, request: Request):
    return await run_analysis(analyze(data.topic))


@app.post("/generate-topic", response_model=TopicResult)
@limiter.limit("100/minute")
async def generate_yapping_topic(data: YappingRequest, request: Request):
    topics = await generate_topic(data.topic)
    if topics is None:
        raise HTTPException(status_code=500, detail="Terjadi kesalahan pada server.")
    return topics


@app.post("/analyze-yapping", response_model=AnalyzeResponse)
@limiter.limit("100/minute")
async def analyze_yapping(topics: TopicResult, request: Request):
    return await run_analysis(analyze_bilingual(topics))
