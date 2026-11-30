"""Image HTTP API backed by a reusable asynchronous Triton client."""

from __future__ import annotations

import asyncio
import io
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

import aiohttp
import numpy as np
import tritonclient.http as triton_http
import tritonclient.http.aio as triton_aio
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from tritonclient.utils import InferenceServerException

from ai_project.config import PROJ_ROOT
from ai_project.serving_artifacts import load_serving_artifacts, read_mapping

TRITON_ERRORS = (aiohttp.ClientError, InferenceServerException, OSError, asyncio.TimeoutError)


@dataclass(frozen=True)
class Prediction:
    class_id: int
    class_name: str
    probabilities: list[float]
    model_name: str
    model_version: str


def load_normalization(path: Path) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    stats = read_mapping(path)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError("stats.json must contain three RGB means and standard deviations")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError("Channel statistics must be finite and standard deviations positive")
    return mean.reshape(3, 1, 1), std.reshape(3, 1, 1)


def preprocess_image(
    content: bytes,
    mean: NDArray[np.float32],
    std: NDArray[np.float32],
    max_image_pixels: int,
) -> NDArray[np.float32]:
    """Match the training RGB/float32/255/CHW transform exactly for 32x32 images."""
    if not content:
        raise HTTPException(400, "Image file is empty")
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise HTTPException(415, "Only PNG and JPEG images are supported")
            if image.width * image.height > max_image_pixels:
                raise HTTPException(413, "Image dimensions exceed the configured limit")
            rgb = image.convert("RGB")
            if rgb.size != (32, 32):
                rgb = rgb.resize((32, 32), resample=Image.Resampling.BILINEAR)
            pixels = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Image dimensions exceed the supported limit") from error
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise HTTPException(400, "File is not a valid PNG or JPEG image") from error
    normalized = (pixels.transpose(2, 0, 1) - mean) / std
    return np.ascontiguousarray(normalized[np.newaxis, ...], dtype=np.float32)


def config_location() -> Path:
    return PROJ_ROOT / os.getenv("SERVING_CONFIG", "configs/serving.yaml")


def create_app(
    config_path: Path | None = None,
    client_factory: Callable[..., Any] | None = None,
) -> FastAPI:
    """Create the service; injected clients allow isolated endpoint tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        selected_config = config_path or config_location()
        config = read_mapping(selected_config)
        preprocessing = config["api"]["preprocessing"]
        expected = {
            "color_mode": "RGB",
            "image_size": [32, 32],
            "resize_only_if_needed": True,
            "resize_interpolation": "bilinear",
            "scale": 255.0,
            "layout": "CHW",
        }
        if any(preprocessing.get(key) != value for key, value in expected.items()):
            raise ValueError("Serving preprocessing must match the CIFAR-10 training contract")
        artifacts = await run_in_threadpool(load_serving_artifacts, selected_config)
        stats_override = os.getenv("SERVING_STATS_PATH")
        stats_path = PROJ_ROOT / stats_override if stats_override else artifacts.stats
        app.state.mean, app.state.std = load_normalization(stats_path)
        app.state.classes = artifacts.classes
        app.state.input_name = config["export"]["input_name"]
        app.state.output_name = config["export"]["output_name"]
        app.state.model_name = os.getenv("TRITON_MODEL_NAME") or config["triton"]["model_name"]
        app.state.model_version = os.getenv("TRITON_MODEL_VERSION") or str(
            config["triton"]["model_version"]
        )
        app.state.max_upload_bytes = int(config["api"]["max_upload_bytes"])
        app.state.max_image_pixels = int(config["api"]["max_image_pixels"])
        if min(app.state.max_upload_bytes, app.state.max_image_pixels) <= 0:
            raise ValueError("Image limits must be positive")
        address = os.getenv("TRITON_HTTP_URL") or config["triton"]["http_url"]
        parsed = urlsplit(address)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("TRITON_HTTP_URL must be an HTTP(S) URL")
        factory = client_factory or triton_aio.InferenceServerClient
        app.state.triton = factory(
            url=parsed.netloc + parsed.path.rstrip("/"),
            ssl=parsed.scheme == "https",
            conn_timeout=float(config["api"]["triton_timeout_seconds"]),
        )
        try:
            yield
        finally:
            await app.state.triton.close()

    app = FastAPI(title="CIFAR-10 prediction service", lifespan=lifespan)

    async def require_ready() -> None:
        try:
            server_ready = await app.state.triton.is_server_ready()
            model_ready = server_ready and await app.state.triton.is_model_ready(
                app.state.model_name, model_version=app.state.model_version
            )
        except TRITON_ERRORS as error:
            raise HTTPException(503, "Triton is unavailable") from error
        if not model_ready:
            raise HTTPException(503, "Triton or the selected model version is not ready")

    @app.get("/health")
    async def health() -> dict[str, str]:
        await require_ready()
        return {
            "status": "ok",
            "model_name": app.state.model_name,
            "model_version": app.state.model_version,
        }

    @app.post("/predict", response_model=Prediction)
    async def predict(file: Annotated[UploadFile, File()]) -> Prediction:
        try:
            content = await file.read(app.state.max_upload_bytes + 1)
        finally:
            await file.close()
        if len(content) > app.state.max_upload_bytes:
            raise HTTPException(413, "Image file exceeds the configured upload limit")
        tensor = await run_in_threadpool(
            preprocess_image, content, app.state.mean, app.state.std, app.state.max_image_pixels
        )
        await require_ready()
        request = triton_http.InferInput(app.state.input_name, tensor.shape, "FP32")
        request.set_data_from_numpy(tensor)
        try:
            result = await app.state.triton.infer(
                app.state.model_name,
                inputs=[request],
                model_version=app.state.model_version,
                outputs=[triton_http.InferRequestedOutput(app.state.output_name)],
            )
        except asyncio.TimeoutError as error:
            raise HTTPException(504, "Triton inference timed out") from error
        except TRITON_ERRORS as error:
            raise HTTPException(503, "Triton inference is unavailable") from error
        scores = np.asarray(result.as_numpy(app.state.output_name), dtype=np.float64)
        if scores.shape != (1, len(app.state.classes)) or not np.all(np.isfinite(scores)):
            raise HTTPException(502, "Triton returned invalid model logits")
        scores = scores[0] - scores[0].max()
        exponentials = np.exp(scores)
        probabilities = exponentials / exponentials.sum()
        class_id = int(probabilities.argmax())
        return Prediction(
            class_id,
            app.state.classes[class_id],
            probabilities.tolist(),
            app.state.model_name,
            app.state.model_version,
        )

    return app


app = create_app()


def main() -> None:
    config = read_mapping(config_location())
    uvicorn.run(
        app,
        host=config["api"]["bind_host"],
        port=int(os.getenv("API_PORT") or config["api"]["port"]),
    )


if __name__ == "__main__":
    main()
