from fastapi import FastAPI, HTTPException
from app.models import ExtractRequest, ExtractResponse
from app.service import process_inputs, preload_model
from loguru import logger
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    logger.info("Starting up and preloading models...")
    preload_model()
    yield
    # Clean up on shutdown if needed
    logger.info("Shutting down...")


app = FastAPI(title="MinerU Extraction Service", lifespan=lifespan)


@app.post("/extract", response_model=ExtractResponse)
async def extract_content(request: ExtractRequest):
    try:
        logger.info(f"Received request for {len(request.inputs)} items")
        data = await process_inputs(request.inputs)

        if "error" in data:
            raise HTTPException(status_code=400, detail=data["error"])

        return ExtractResponse(**data)

    except Exception as e:
        logger.exception("Error processing request")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "ok"}
