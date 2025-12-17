from fastapi import FastAPI, HTTPException
import io
import asyncio
import aiofiles
from typing import List, Any
import httpx
import uuid
import os
from pathlib import Path

from PIL import Image
from mineru_vl_utils import MinerUClient
from loguru import logger
from contextlib import asynccontextmanager
from app.models import ExtractRequest, ExtractResponse
from dotenv import load_dotenv

load_dotenv()
async_llm = None  # Not needed for remote client

client = MinerUClient(
    backend="http-client",
    server_url=os.getenv("MINERU_SERVER_URL"),  # User provided OpenAI compatible server
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup (One-time load) - Client init is lightweight
    logger.info("Starting up...")
    yield
    # Clean up on shutdown if needed
    logger.info("Shutting down...")


app = FastAPI(title="MinerU Extraction Service", lifespan=lifespan)


async def download_read_image(
    image_path: str, client: httpx.AsyncClient
) -> Image.Image:
    if image_path.startswith("http://") or image_path.startswith("https://"):
        try:
            resp = await client.get(image_path, follow_redirects=True)
            resp.raise_for_status()
            image_data = resp.content
        except Exception as e:
            logger.error(f"Failed to download {image_path}: {e}")
            return None
    else:
        try:
            async with aiofiles.open(image_path, "rb") as f:
                image_data = await f.read()
        except Exception as e:
            logger.error(f"Failed to read file {image_path}: {e}")
            return None

    try:
        return Image.open(io.BytesIO(image_data))
    except Exception as e:
        logger.error(f"Failed to open image {image_path}: {e}")
        return None


async def process_images(image_paths: List[str]):
    # Parallelize downloading/reading
    async with httpx.AsyncClient() as http_client:
        tasks = [download_read_image(path, http_client) for path in image_paths]
        images = await asyncio.gather(*tasks)

    # Filter None images
    images = [img for img in images if img is not None]

    if not images:
        return {"results": {}, "error": "No valid images processed"}

    # Use batch extraction
    extracted_blocks_list = await client.aio_batch_two_step_extract(images)

    # 1. Logo Detection
    LOGO_SIZE_THRESHOLD = int(os.getenv("LOGO_SIZE_THRESHOLD", 100))

    for original_image, blocks in zip(images, extracted_blocks_list):
        if not blocks:
            continue

        img_width, img_height = original_image.size

        for block in blocks:
            # Logic from user's manual edit: type is 'unknown' if small
            b_type = getattr(block, "type", "text")
            b_bbox = getattr(block, "bbox", None)

            if str(b_type).lower() in [
                "image",
                "code",
                "algorithm",
                "equation",
                "equation_block",
            ]:
                if b_bbox:
                    # Normalize/Denormalize check
                    x1, y1, x2, y2 = b_bbox
                    # If coordinates are normalized (<=1.0), scale them
                    if all(0.0 <= c <= 1.0 for c in b_bbox):
                        x1 *= img_width
                        x2 *= img_width
                        y1 *= img_height
                        y2 *= img_height

                    w = x2 - x1
                    h = y2 - y1

                    # Heuristic: If detecting small icon/logo
                    if w < LOGO_SIZE_THRESHOLD and h < LOGO_SIZE_THRESHOLD:
                        try:
                            block.type = (
                                "unknown"  # User preferred 'unknown' over 'logo'
                            )
                            logger.info(
                                f"Detected logo (small image): {w:.1f}x{h:.1f} at {b_bbox}"
                            )
                        except AttributeError:
                            if isinstance(block, dict):
                                block["type"] = "unknown"

    return {"results": extracted_blocks_list}
    # 2. Process Results (Crop & Format) - Optimized with asyncio
    # return await process_extraction_results(images, extracted_blocks_list)


async def process_single_document(
    i: int, original_image: Image.Image, blocks: List[Any], request_id: str
):
    """
    Process a single document: crop images and build content string.
    Runs heavy I/O and CPU bound crop/save operations in a thread.
    """
    output_base = Path("output") / request_id
    doc_key = f"doc_{i}"
    doc_dir = output_base / doc_key
    images_dir = doc_dir / "images"

    # Create dirs
    # Blocking I/O, but fast for dirs. Can be offloaded if strict strict.
    images_dir.mkdir(parents=True, exist_ok=True)

    img_width, img_height = original_image.size
    combined_text_parts = []
    serialized_blocks = []

    if blocks:
        for b_idx, block in enumerate(blocks):
            # content, bbox, type
            b_content = getattr(block, "content", None)
            b_bbox = getattr(block, "bbox", None)  # [x1, y1, x2, y2]
            b_type = getattr(block, "type", "text")

            # Fallback for dict
            if isinstance(block, dict):
                b_content = block.get("content")
                b_bbox = block.get("bbox")
                b_type = block.get("type", "text")

            block_data = {"type": str(b_type), "bbox": b_bbox, "content": b_content}

            b_type_str = str(b_type).lower()

            if b_type_str in ["image", "figure", "table_image", "drawing"]:
                if b_bbox:
                    # Offload the cropping and saving
                    result = await asyncio.to_thread(
                        crop_and_save_image, original_image, b_bbox, b_idx, images_dir
                    )

                    if result:
                        rel_path, save_path_str = result
                        block_data["image_path"] = save_path_str
                        placeholder = f"![image]({rel_path})"
                        combined_text_parts.append(placeholder)
                        logger.info(f"Appended placeholder: {placeholder}")

                        if b_content:
                            combined_text_parts.append(str(b_content))
                    else:
                        # Crop failed
                        combined_text_parts.append(str(b_content) if b_content else "")

            elif b_type_str == "logo":
                # Handle explicit logo type if it ever appears (legacy or model output)
                if b_content:
                    combined_text_parts.append(str(b_content))
            else:
                # Text or other blocks
                if b_content:
                    combined_text_parts.append(str(b_content))

            serialized_blocks.append(block_data)

    full_c = "\n\n".join(combined_text_parts)
    return doc_key, {
        "full_content": full_c,
        "blocks": serialized_blocks,
        "storage_path": str(doc_dir.absolute()),
    }


def crop_and_save_image(original_image, bbox, b_idx, images_dir):
    """
    Sync function to run in thread pool.
    """
    try:
        img_width, img_height = original_image.size
        x1, y1, x2, y2 = bbox
        if all(0.0 <= c <= 1.0 for c in bbox):
            x1 *= img_width
            x2 *= img_width
            y1 *= img_height
            y2 *= img_height

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(img_width, int(x2))
        y2 = min(img_height, int(y2))

        if x2 > x1 and y2 > y1:
            crop_img = original_image.crop((x1, y1, x2, y2))
            if crop_img.mode in ("RGBA", "P"):
                crop_img = crop_img.convert("RGB")

            saved_filename = f"img_{b_idx}.jpg"
            save_path = images_dir / saved_filename
            crop_img.save(save_path, "JPEG")

            return f"images/{saved_filename}", str(save_path)
        else:
            return None
    except Exception as e:
        logger.error(f"Error cropping: {e}")
        return None


async def process_extraction_results(
    images: List[Image.Image], extracted_blocks_list: List[Any]
):
    """
    Crops images, saves them to disk, and formats the final result using asyncio.
    """
    request_id = str(uuid.uuid4())
    output_base = Path("output") / request_id
    output_base.mkdir(parents=True, exist_ok=True)

    tasks = []
    for i, (original_image, blocks) in enumerate(zip(images, extracted_blocks_list)):
        tasks.append(process_single_document(i, original_image, blocks, request_id))

    results = await asyncio.gather(*tasks)

    formatted_results = dict(results)

    return {"results": formatted_results}


@app.post("/extract", response_model=ExtractResponse)
async def extract_content(request: ExtractRequest):
    try:
        logger.info(f"Received request for {len(request.inputs)} items")
        data = await process_images(request.inputs)

        logger.info("Processing completed")

        return {
            "results": data["results"],
            "backend": "http-client",
            "version": os.getenv("MINERU_VL_SERVER", "2.5"),
        }

    except Exception as e:
        logger.exception("Error processing request")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    return {"status": "ok"}
