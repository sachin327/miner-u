from fastapi import FastAPI, HTTPException
import io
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


async def process_images(image_paths: List[str]):
    images = []
    async with httpx.AsyncClient() as http_client:
        for image_path in image_paths:
            if image_path.startswith("http://") or image_path.startswith("https://"):
                try:
                    resp = await http_client.get(image_path, follow_redirects=True)
                    resp.raise_for_status()
                    image_data = resp.content
                except Exception as e:
                    logger.error(f"Failed to download {image_path}: {e}")
                    continue
            else:
                try:
                    async with aiofiles.open(image_path, "rb") as f:
                        image_data = await f.read()
                except Exception as e:
                    logger.error(f"Failed to read file {image_path}: {e}")
                    continue

            images.append(Image.open(io.BytesIO(image_data)))

    if not images:
        return {"results": [], "error": "No valid images processed"}

    # Use batch extraction
    # aio_batch_two_step_extract takes a list of images and returns a list of results
    extracted_blocks_list = await client.aio_batch_two_step_extract(images)

    # 1. Logo Detection
    # Check dimensions and update type to 'logo' if small
    LOGO_SIZE_THRESHOLD = int(
        os.getenv("LOGO_SIZE_THRESHOLD", 100)
    )  # px (width or height)

    for original_image, blocks in zip(images, extracted_blocks_list):
        if not blocks:
            continue

        img_width, img_height = original_image.size

        for block in blocks:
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
                        # Update type to logo
                        # Assuming block is mutable or we can set attr
                        try:
                            block.type = "unknown"
                            logger.info(f"Detected logo: {w:.1f}x{h:.1f} at {b_bbox}")
                        except AttributeError:
                            # If block is a dict or immutable (unlikely for objects)
                            if isinstance(block, dict):
                                block["type"] = "unknown"

    # 2. Process Results (Crop & Format)
    return process_extraction_results(images, extracted_blocks_list)


def process_extraction_results(
    images: List[Image.Image], extracted_blocks_list: List[Any]
):
    """
    Crops images, saves them to disk, and formats the final result.
    """
    request_id = str(uuid.uuid4())
    output_base = Path("output") / request_id
    output_base.mkdir(parents=True, exist_ok=True)

    formatted_results = {}

    for i, (original_image, blocks) in enumerate(zip(images, extracted_blocks_list)):
        doc_key = f"doc_{i}"
        doc_dir = output_base / doc_key
        images_dir = doc_dir / "images"
        # Only create images dir if we actually save images? Created lazily or upfront.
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

                logger.info(f"Block {b_idx}: type={b_type}, bbox={b_bbox}")

                block_data = {"type": str(b_type), "bbox": b_bbox, "content": b_content}

                b_type_str = str(b_type).lower()

                # ONLY crop if it is an actual image/figure, NOT a logo
                if b_type_str in ["image", "figure", "table_image", "drawing"]:
                    if b_bbox:
                        try:
                            # Normalize/Denormalize
                            x1, y1, x2, y2 = b_bbox
                            if all(0.0 <= c <= 1.0 for c in b_bbox):
                                x1 *= img_width
                                x2 *= img_width
                                y1 *= img_height
                                y2 *= img_height

                            # Ensure bounds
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

                                # Update block info
                                full_rel_path = f"images/{saved_filename}"
                                block_data["image_path"] = str(save_path)

                                # Add placeholder
                                placeholder = f"![image]({full_rel_path})"
                                combined_text_parts.append(placeholder)
                                logger.info(f"Appended placeholder: {placeholder}")

                                if b_content:
                                    combined_text_parts.append(str(b_content))
                            else:
                                logger.warning(
                                    f"Invalid crop dims: {x1},{y1},{x2},{y2}"
                                )

                        except Exception as e:
                            logger.error(f"Failed to crop image {b_idx}: {e}")
                            combined_text_parts.append(
                                str(b_content) if b_content else ""
                            )

                elif b_type_str == "logo":
                    # It's a logo. Do NOT crop. Do NOT add image placeholder.
                    # Just append content if any? Or maybe [LOGO]?
                    # User request: "extract the images only not the logo then combine the whole output"
                    # Usually logos don't have text content property unless OCR'd.
                    if b_content:
                        combined_text_parts.append(str(b_content))
                    # block_data is already added with type='logo'

                else:
                    # Text or other blocks
                    if b_content:
                        combined_text_parts.append(str(b_content))

                serialized_blocks.append(block_data)

        full_c = "\n\n".join(combined_text_parts)
        logger.info(f"Combined Content len: {len(full_c)}")

        formatted_results[doc_key] = {
            "full_content": full_c,
            "blocks": serialized_blocks,
            "storage_path": str(doc_dir.absolute()),
        }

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
