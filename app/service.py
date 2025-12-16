import os
import io
import time
import json
import base64
import hashlib
import logging
import asyncio
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Union

import aiohttp
import httpx
import fitz  # PyMuPDF
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from loguru import logger

# Check if vllm is available (it should be)
try:
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.engine.arg_utils import AsyncEngineArgs
    from mineru_vl_utils import MinerUClient as MinerUVLClient
    from mineru_vl_utils import MinerULogitsProcessor
except ImportError as e:
    logger.error(f"Failed to import VLM dependencies: {e}")
    # Fallback or exit? For now we assume they installed correctly.
    raise e

from app.utils import download_file, get_unique_dir, cleanup_dir

# --- CONFIGURATION ---
# 1. MinerU (OCR) Config
MINERU_MODEL_NAME = os.getenv("MINERU_MODEL_NAME", "opendatalab/MinerU2.5-2509-1.2B")
GPU_MEMORY_UTILIZATION = float(os.getenv("GPU_MEMORY_UTILIZATION", "0.30"))
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "4096"))

# 2. Vision/Captioning Config
VISION_API_BASE = os.getenv(
    "MEDGEMMA_SMALL_URL", os.getenv("VISION_API_BASE", "http://10.10.110.24:30000/v1")
)
VISION_API_KEY = os.getenv("VISION_API_KEY", "EMPTY")
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME", "google/gemma-3-4b-it")
ENABLE_VISION = os.getenv("ENABLE_VISION", "true").lower() == "true"

# Global Singleton Instances
_global_async_llm: Optional[AsyncLLM] = None
_global_mineru_vl_client: Optional[MinerUVLClient] = None
_global_init_lock = asyncio.Lock()


class VisionProcessor:
    """
    Service for processing images using a Vision LLM (via OpenAI-compatible API)
    to generate semantic descriptions.
    """

    def __init__(self):
        self.base_url = VISION_API_BASE
        self.api_key = VISION_API_KEY
        self.model_name = VISION_MODEL_NAME

        # Standard OpenAI-compatible client settings
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=60.0,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=50),
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        self._cache = {}

    def _encode_image(self, image: Image.Image) -> str:
        """Resize and encode image to base64."""
        max_size = 1024
        if image.width > max_size or image.height > max_size:
            image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        if image.mode != "RGB":
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    async def generate_caption(
        self, image: Image.Image, context: str = "medical"
    ) -> str:
        """Generate a description for the image."""
        if not ENABLE_VISION:
            return ""

        try:
            b64_image = await asyncio.to_thread(self._encode_image, image)

            # Simple cache check
            img_hash = hashlib.md5(b64_image.encode()).hexdigest()
            if img_hash in self._cache:
                return self._cache[img_hash]

            prompt = "Describe this image."
            if "medical" in context:
                prompt = "You are a medical imaging expert. Describe the anatomical structures, imaging modality, and any visible abnormalities in this image concisely."
            elif "chart" in context:
                prompt = "You are a data analyst. Summarize the key trends, axis labels, and data points shown in this chart."

            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64_image}"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.1,
            }

            resp = await self.client.post("/chat/completions", json=payload)

            if resp.status_code != 200:
                logger.warning(f"Vision API Error ({resp.status_code}): {resp.text}")
                return ""

            result = resp.json()
            description = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )

            self._cache[img_hash] = description
            return description

        except Exception as e:
            logger.error(f"Vision processing failed: {e}")
            return ""

    async def process_batch(
        self, images_with_context: List[Tuple[Image.Image, str]]
    ) -> List[str]:
        """Process multiple images concurrently."""
        tasks = [self.generate_caption(img, ctx) for img, ctx in images_with_context]
        return await asyncio.gather(*tasks)


vision_processor = VisionProcessor()


async def initialize_mineru_model() -> None:
    await _get_global_mineru_client()
    logger.info("✅ MinerU model initialized")


async def _get_global_mineru_client() -> MinerUVLClient:
    global _global_async_llm, _global_mineru_vl_client
    if _global_mineru_vl_client:
        return _global_mineru_vl_client

    async with _global_init_lock:
        if _global_mineru_vl_client:
            return _global_mineru_vl_client

        logger.info(f"Initializing MinerU model: {MINERU_MODEL_NAME}")
        engine_args = AsyncEngineArgs(
            model=MINERU_MODEL_NAME,
            logits_processors=[MinerULogitsProcessor],
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_model_len=MAX_MODEL_LEN,
            enforce_eager=True,
            trust_remote_code=True,
        )
        _global_async_llm = AsyncLLM.from_engine_args(engine_args)
        _global_mineru_vl_client = MinerUVLClient(
            backend="vllm-async-engine",
            vllm_async_llm=_global_async_llm,
        )
        return _global_mineru_vl_client


class MinerUClientWrapper:
    def __init__(self):
        pass

    def _pdf_to_images(self, pdf_bytes: bytes) -> List[Image.Image]:
        images = []
        pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i in range(pdf_doc.page_count):
            pix = pdf_doc[i].get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
        return images

    def _extract_embedded_images(
        self, pdf_bytes: bytes
    ) -> Dict[int, List[Image.Image]]:
        embedded = {}
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for i in range(doc.page_count):
            page_imgs = []
            for img_info in doc.get_page_images(i):
                xref = img_info[0]
                pix = fitz.Pixmap(doc, xref)
                if pix.n - pix.alpha < 4:
                    try:
                        page_imgs.append(Image.open(io.BytesIO(pix.tobytes("png"))))
                    except Exception:
                        continue
            if page_imgs:
                embedded[i + 1] = page_imgs
        return embedded

    def _extract_content_from_blocks(
        self, blocks: List[Dict[str, Any]], page_num: int
    ) -> Dict[str, Any]:
        clean_blocks = []
        full_text_parts = []

        for block in blocks:
            if not isinstance(block, dict):
                if hasattr(block, "__dict__"):
                    block = block.__dict__
                else:
                    continue

            content = block.get("content") or block.get("text", "")
            block_type = block.get("type", "text")

            if not content and block_type != "image":
                continue

            # Placeholder for image; content will be filled by VisionProcessor later
            if block_type == "image":
                content = "[Image detected]"

            item = {
                "type": block_type,
                "content": content,
                "bbox": block.get("bbox", []),
                "page": page_num,
            }
            clean_blocks.append(item)

            if content and block_type != "image":
                full_text_parts.append(str(content))

        return {"blocks": clean_blocks, "full_text": "\n\n".join(full_text_parts)}

    async def process_file_content(
        self,
        file_bytes: bytes,
        filename: str,
        image_save_dir: Optional[Path] = None,
        is_pdf: bool = False,
    ) -> Dict[str, Any]:
        start_time = time.time()
        mineru_client = await _get_global_mineru_client()

        try:
            # 1. Prep Images for OCR
            embedded_images = {}
            if is_pdf:
                images = await asyncio.to_thread(
                    self._pdf_to_images, pdf_bytes=file_bytes
                )
                # Extract raw high-res images for captioning
                embedded_images = await asyncio.to_thread(
                    self._extract_embedded_images, pdf_bytes=file_bytes
                )
            else:
                image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                images = [image]
                embedded_images = {1: [image]}

            # Save images if requested
            saved_images = {}
            if image_save_dir:
                image_save_dir.mkdir(parents=True, exist_ok=True)
                # If single image input, save it
                if not is_pdf and len(images) == 1:
                    save_path = image_save_dir / f"page_1.jpg"
                    images[0].save(save_path)
                    saved_images["page_1.jpg"] = str(save_path)

                # Also save embedded/extracted/page images from PDF?
                # For PDF, let's save page images
                if is_pdf:
                    for i, img in enumerate(images):
                        save_path = image_save_dir / f"page_{i+1}.jpg"
                        img.save(save_path)
                        saved_images[f"page_{i+1}.jpg"] = str(save_path)

            # 2. Run MinerU OCR (Batch)
            logger.info(f"Running MinerU OCR on {len(images)} pages...")
            ocr_results = await mineru_client.aio_batch_two_step_extract(images=images)

            # 3. Process Blocks & Prepare for Vision
            final_blocks = []
            all_text = []
            images_to_caption = []  # (Image, BlockReference)

            for i, page_blocks in enumerate(ocr_results):
                page_num = i + 1
                parsed = self._extract_content_from_blocks(page_blocks, page_num)
                page_blocks_clean = parsed["blocks"]

                # Match figures to embedded images for captioning
                if page_num in embedded_images:
                    available_imgs = embedded_images[page_num]
                    img_idx = 0

                    for block in page_blocks_clean:
                        if block["type"] in ["image", "figure"] and img_idx < len(
                            available_imgs
                        ):
                            # Found a figure block, let's caption the corresponding high-res image
                            target_image = available_imgs[img_idx]
                            images_to_caption.append(
                                (target_image, block)
                            )  # Queue for batch processing

                            # Save this specific figure image if needed?
                            # For simplified image storage, we already saved full pages.
                            # If user wants individual component images:
                            if image_save_dir:
                                fig_name = f"page_{page_num}_fig_{img_idx}.jpg"
                                fig_path = image_save_dir / fig_name
                                target_image.save(fig_path)
                                saved_images[fig_name] = str(fig_path)
                                # Update block info with local path?
                                block["image_path"] = str(fig_path)

                            img_idx += 1

                final_blocks.extend(page_blocks_clean)
                if parsed["full_text"]:
                    all_text.append(f"--- PAGE {page_num} ---\n{parsed['full_text']}")

            # 4. Run Vision Processor (Parallel Captioning)
            if images_to_caption:
                logger.info(
                    f"Generating captions for {len(images_to_caption)} images..."
                )
                # Prepare batch
                batch_inputs = [(img, "medical image") for img, _ in images_to_caption]
                descriptions = await vision_processor.process_batch(batch_inputs)

                # Inject descriptions back into blocks
                for (_, block), desc in zip(images_to_caption, descriptions):
                    if desc:
                        block["content"] = f"[Visual Description]: {desc}"
                        # Append to full text so RAG can see it
                        all_text.append(f"\n[Image on Page {block['page']}]: {desc}")

            return {
                "filename": filename,
                "status": "success",
                "latency_sec": round(time.time() - start_time, 2),
                "total_pages": len(images),
                "full_text": "\n\n".join(all_text),
                "blocks": final_blocks,
                "storage_path": str(image_save_dir) if image_save_dir else None,
                "saved_images": saved_images,
            }

        except Exception as e:
            logger.error(f"Error processing {filename}: {e}")
            return {"filename": filename, "status": "error", "error": str(e)}


mineru_wrapper = MinerUClientWrapper()


async def process_inputs(
    inputs: List[str], output_base_dir: str = "./output"
) -> Dict[str, Any]:
    unique_dir = get_unique_dir(output_base_dir)
    unique_dir = unique_dir.resolve()

    download_dir = unique_dir / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    tasks = []

    # We will process each input sequentially or parallel?
    # Parallel is better.

    processed_files = []  # List of (bytes, filename, savedir)

    for i, input_src in enumerate(inputs):
        path = None
        try:
            if input_src.startswith("http://") or input_src.startswith("https://"):
                path = await download_file(input_src, download_dir)
            else:
                path = Path(input_src)

            if path and path.exists():
                with open(path, "rb") as f:
                    content = f.read()

                filename = path.name
                doc_name = f"doc_{i}"
                doc_save_dir = unique_dir / doc_name

                is_pdf = filename.lower().endswith(".pdf")

                # If it's an image, pass to wrapper
                # If it's pdf, pass to wrapper
                # MinerUClientWrapper handles both if we tell it is_pdf

                processed_files.append(
                    (content, filename, doc_save_dir, is_pdf, doc_name)
                )
        except Exception as e:
            logger.error(f"Failed to prepare input {input_src}: {e}")
            results[f"doc_{i}"] = {"error": str(e)}

    # Now run processing
    process_tasks = []
    for content, filename, save_dir, is_pdf, doc_name in processed_files:
        process_tasks.append(
            mineru_wrapper.process_file_content(
                content, filename, image_save_dir=save_dir, is_pdf=is_pdf
            )
        )

    processed_results = await asyncio.gather(*process_tasks)

    for (content, filename, save_dir, is_pdf, doc_name), res in zip(
        processed_files, processed_results
    ):
        results[doc_name] = res

    return {"results": results}
