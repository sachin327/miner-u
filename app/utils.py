import os
import shutil
import aiofiles
import httpx
from pathlib import Path
from typing import List
from loguru import logger
import uuid


async def download_file(url: str, save_dir: Path) -> Path:
    """Download a file from a URL to a directory."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(url, follow_redirects=True)
            resp.raise_for_status()

            # Try to get filename from URL
            filename = url.split("/")[-1]
            if not filename or "?" in filename:
                filename = f"{uuid.uuid4()}.jpg"  # Default to jpg if unknown, MinerU handles detection usually

            save_path = save_dir / filename
            async with aiofiles.open(save_path, "wb") as f:
                await f.write(resp.content)
            return save_path
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        raise


def get_unique_dir(base_dir: str) -> Path:
    unique_dir = Path(base_dir) / str(uuid.uuid4())
    unique_dir.mkdir(parents=True, exist_ok=True)
    return unique_dir


def cleanup_dir(dir_path: Path):
    if dir_path.exists():
        shutil.rmtree(dir_path, ignore_errors=True)
