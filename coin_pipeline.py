"""이미지 디코딩과 동전 인식 과정을 Streamlit 화면에서 분리한다."""

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from coin_accounting import CoinSummary, summarize_classifications
from coin_classification import CoinClassification, classify_coin_candidates
from coin_detection import CoinCandidate, detect_coin_candidates, draw_coin_candidates


@dataclass(frozen=True)
class CoinAnalysis:
    candidates: list[CoinCandidate]
    classifications: list[CoinClassification]
    summary: CoinSummary
    annotated_image: np.ndarray


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """이미지 바이트를 메모리에서 디코딩해 OpenCV BGR 배열로 반환한다."""
    if not image_bytes:
        raise ValueError("이미지 데이터가 비어 있습니다.")

    try:
        with Image.open(BytesIO(image_bytes)) as source_image:
            oriented_image = ImageOps.exif_transpose(source_image)
            rgb_image = np.asarray(oriented_image.convert("RGB"))
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "이미지를 읽을 수 없습니다. PNG, JPEG, WEBP, BMP 또는 TIFF 파일인지 확인하세요."
        ) from error

    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


def analyze_coin_image(
    image: np.ndarray,
    pixels_per_mm: float | None = None,
) -> CoinAnalysis:
    """후보 검출, 종류 분류, 집계와 후보 표시 이미지를 만든다."""
    candidates, _ = detect_coin_candidates(image)
    classifications = classify_coin_candidates(
        image,
        candidates,
        pixels_per_mm=pixels_per_mm,
    )
    summary = summarize_classifications(classifications)
    annotated_image = draw_coin_candidates(image, candidates)

    return CoinAnalysis(
        candidates=candidates,
        classifications=classifications,
        summary=summary,
        annotated_image=annotated_image,
    )


def to_display_image(image: np.ndarray) -> np.ndarray:
    """OpenCV BGR 배열을 Streamlit에서 표시할 RGB 배열로 변환한다."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    raise ValueError("화면 표시를 지원하지 않는 이미지 형식입니다.")
