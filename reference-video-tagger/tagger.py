import hashlib
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


UNCLEAR = "Unclear"
BATCH_SIZE = 16
MAX_EXAMPLE_BYTES = 15 * 1024 * 1024


@dataclass(frozen=True)
class Example:
    id: int
    tag: str
    filename: str
    jpeg: bytes


@dataclass(frozen=True)
class Prediction:
    timestamp: float
    thumbnail: bytes
    tag: str
    closest_tag: str
    similarity: float
    runner_up: str
    margin: float | None
    reason: str


class ExampleStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS examples (
                    id INTEGER PRIMARY KEY,
                    tag_key TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    jpeg BLOB NOT NULL,
                    UNIQUE(tag_key, digest)
                )
                """)

    def list_examples(self) -> list[Example]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, tag, filename, jpeg FROM examples ORDER BY tag_key, id")
            return [Example(*row) for row in rows]

    def save(self, tag: str, files: list[tuple[str, bytes]]) -> int:
        tag = " ".join(tag.split())
        if not tag or tag.casefold() == UNCLEAR.casefold():
            raise ValueError("Enter a tag name other than 'Unclear'.")
        if not files:
            raise ValueError("Upload at least one example image.")

        tag_key = tag.casefold()
        images = [(filename, prepare_example(filename, contents)) for filename, contents in files]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT tag FROM examples WHERE tag_key = ? LIMIT 1", (tag_key,)).fetchone()
            if existing:
                tag = existing[0]
            db.executemany(
                "INSERT OR IGNORE INTO examples (tag_key, tag, filename, digest, jpeg) VALUES (?, ?, ?, ?, ?)",
                [(tag_key, tag, filename, hashlib.sha256(jpeg).hexdigest(), jpeg) for filename, jpeg in images],
            )
            return db.total_changes

    def remove(self, example_id: int) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM examples WHERE id = ?", (example_id,))


def encode_jpeg(image: Image.Image, max_side: int) -> bytes:
    image = image.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def prepare_example(filename: str, contents: bytes) -> bytes:
    if len(contents) > MAX_EXAMPLE_BYTES:
        raise ValueError(f"{filename} exceeds the 15 MB limit for an example image.")
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError(f"{filename} needs to be a JPEG, PNG, or WebP image.")
            if image.width * image.height > 32_000_000:
                raise ValueError(f"{filename} exceeds 32 megapixels. Resize it and try again.")
            oriented = ImageOps.exif_transpose(image).convert("RGBA")
            background = Image.new("RGBA", oriented.size, "white")
            rgb = Image.alpha_composite(background, oriented).convert("RGB")
            return encode_jpeg(rgb, max_side=800)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ValueError(f"Could not read {filename} as an image.") from error


class ImageEncoder:
    def __init__(self):
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.model = mobilenet_v3_small(weights=weights).eval()
        self.model.classifier = nn.Identity()
        self.preprocess = weights.transforms()

    @torch.inference_mode()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        # Padding preserves the entire scene for landscape and portrait videos.
        batch = torch.stack([
            self.preprocess(ImageOps.pad(image, (256, 256), color=(124, 116, 104)))
            for image in images
        ])
        features = self.model(batch)
        return torch.nn.functional.normalize(features, dim=1).numpy()


def reference_bank(examples: list[Example], encoder: ImageEncoder) -> dict[str, np.ndarray]:
    grouped = {}
    for offset in range(0, len(examples), BATCH_SIZE):
        batch = examples[offset:offset + BATCH_SIZE]
        images = []
        for example in batch:
            with Image.open(BytesIO(example.jpeg)) as image:
                images.append(image.convert("RGB"))
        for example, vector in zip(batch, encoder.encode(images)):
            grouped.setdefault(example.tag, []).append(vector)
    return {tag: np.stack(vectors) for tag, vectors in grouped.items()}


def classify(timestamp, thumbnail, vector, bank, minimum_similarity, minimum_margin) -> Prediction:
    matches = sorted(
        ((tag, float(np.clip((references @ vector).max(), -1, 1))) for tag, references in bank.items()),
        key=lambda match: match[1],
        reverse=True,
    )
    best_tag, best_score = matches[0]
    runner_up, second_score = matches[1] if len(matches) > 1 else ("", None)
    margin = None if second_score is None else best_score - second_score

    reason = ""
    if best_score < minimum_similarity:
        reason = "The frame is too different from the example images."
    elif margin is not None and margin < minimum_margin:
        reason = "The two closest tags scored too similarly."

    return Prediction(timestamp, thumbnail, UNCLEAR if reason else best_tag, best_tag, best_score, runner_up, margin, reason)


def sample_video(contents: bytes, interval: float):
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("The sampling interval must be positive.")
    with av.open(BytesIO(contents)) as video:
        if not video.streams.video:
            raise ValueError("This file does not contain a video track.")
        stream = video.streams.video[0]
        start = float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        next_sample = 0.0
        for frame in video.decode(stream):
            if frame.time is None:
                continue
            if start is None:
                start = frame.time
            timestamp = max(0.0, frame.time - start)
            if timestamp + 1e-6 < next_sample:
                continue
            next_sample = (math.floor((timestamp + 1e-6) / interval) + 1) * interval
            image = frame.to_image()
            image.thumbnail((720, 720), Image.Resampling.LANCZOS)
            yield round(timestamp, 3), image


def analyze_video(contents, interval, bank, encoder, minimum_similarity, minimum_margin, update):
    if not bank:
        raise ValueError("Add a tag with example images before analyzing video.")
    results = []
    batch = []

    def predict_batch(samples):
        vectors = encoder.encode([image for _, image in samples])
        results.extend(
            classify(timestamp, encode_jpeg(image, 540), vector, bank, minimum_similarity, minimum_margin)
            for (timestamp, image), vector in zip(samples, vectors)
        )
        update(len(results))

    for sample in sample_video(contents, interval):
        batch.append(sample)
        if len(batch) == BATCH_SIZE:
            predict_batch(batch)
            batch.clear()
    if batch:
        predict_batch(batch)
    if not results:
        raise ValueError("The video had no readable frames with timestamps.")
    return results
