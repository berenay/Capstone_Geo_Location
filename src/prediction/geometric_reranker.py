"""CLIP adaylarını SuperPoint + LightGlue ve RANSAC ile yeniden sıralar."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from transformers import pipeline

from src.data.image_loader import load_rgb_image

LIGHTGLUE_MODEL_ID = "ETH-CVG/lightglue_superpoint"


def load_matcher(device: int = -1):
    """Hugging Face Transformers içindeki SuperPoint + LightGlue modelini yükler."""
    return pipeline(
        task="keypoint-matching",
        model=LIGHTGLUE_MODEL_ID,
        device=device,
    )


def _point(match: dict[str, Any], key: str) -> tuple[float, float] | None:
    value = match.get(key)
    if not isinstance(value, dict) or "x" not in value or "y" not in value:
        return None
    return float(value["x"]), float(value["y"])


def geometric_match_score(
    matcher,
    query_image: Image.Image,
    reference_path: Path,
    ransac_threshold_px: float = 5.0,
) -> dict[str, int | float]:
    """Bir fotoğraf çiftindeki LightGlue eşleşmelerinin RANSAC iç-örneklerini sayar."""
    reference_image = load_rgb_image(reference_path)
    matches = matcher([query_image, reference_image], threshold=0.0)
    if isinstance(matches, dict):
        matches = [matches]

    points_query: list[tuple[float, float]] = []
    points_reference: list[tuple[float, float]] = []
    for match in matches or []:
        if not isinstance(match, dict):
            continue
        point_query = _point(match, "keypoint_image_0")
        point_reference = _point(match, "keypoint_image_1")
        if point_query is not None and point_reference is not None:
            points_query.append(point_query)
            points_reference.append(point_reference)

    count = len(points_query)
    if count < 4:
        return {"matches": count, "inliers": 0, "inlier_ratio": 0.0}

    _homography, mask = cv2.findHomography(
        np.asarray(points_query, dtype=np.float32),
        np.asarray(points_reference, dtype=np.float32),
        cv2.RANSAC,
        ransac_threshold_px,
    )
    inliers = int(mask.ravel().sum()) if mask is not None else 0
    return {
        "matches": count,
        "inliers": inliers,
        "inlier_ratio": inliers / count if count else 0.0,
    }


def rerank_candidates(
    query_path: Path,
    paths: list[Path],
    candidates: list[tuple[int, float]],
    matcher,
) -> list[tuple[int, float, int, int, float]]:
    """Top-K CLIP adaylarını RANSAC iç-örnek sayısı, sonra CLIP skoru ile sıralar."""
    query_image = load_rgb_image(query_path)
    reranked: list[tuple[int, float, int, int, float]] = []
    for index, cosine_score in candidates:
        geometry = geometric_match_score(matcher, query_image, paths[index])
        reranked.append(
            (
                index,
                float(cosine_score),
                int(geometry["inliers"]),
                int(geometry["matches"]),
                float(geometry["inlier_ratio"]),
            )
        )

    reranked.sort(key=lambda item: (item[2], item[4], item[1]), reverse=True)
    return reranked

