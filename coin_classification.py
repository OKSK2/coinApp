"""색상과 숫자 모양을 이용한 동전 후보 분류 기능."""

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np

from coin_detection import CoinCandidate


_DIAMETERS_MM = {50: 21.6, 100: 24.0, 500: 26.5}
_TEXT_SCORE_MINIMUM = 0.38
_TEXT_SCORE_MARGIN = 0.04


@dataclass(frozen=True)
class CoinClassification:
    """후보의 분류 결과와 불확실할 때의 제안 종류."""

    candidate: CoinCandidate
    denomination: int | None
    suggested_denomination: int | None
    is_certain: bool
    reason: str


def _normalize_text_mask(mask: np.ndarray) -> np.ndarray | None:
    points = cv2.findNonZero(mask.astype(np.uint8))
    if points is None:
        return None

    x, y, width, height = cv2.boundingRect(points)
    cropped = mask[y : y + height, x : x + width].astype(np.uint8)
    scale = min(40 / height, 110 / width)
    resized = cv2.resize(
        cropped,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_NEAREST,
    )

    normalized = np.zeros((50, 120), dtype=np.uint8)
    offset_x = (normalized.shape[1] - resized.shape[1]) // 2
    normalized[5 : 5 + resized.shape[0], offset_x : offset_x + resized.shape[1]] = resized
    return normalized


def _extract_center_text(gray: np.ndarray, candidate: CoinCandidate) -> np.ndarray | None:
    crop_radius = max(3, round(candidate.radius * 0.48))
    left = max(0, candidate.center_x - crop_radius)
    right = min(gray.shape[1], candidate.center_x + crop_radius + 1)
    top = max(0, candidate.center_y - crop_radius)
    bottom = min(gray.shape[0], candidate.center_y + crop_radius + 1)
    crop = gray[top:bottom, left:right]
    center_x = candidate.center_x - left
    center_y = candidate.center_y - top

    y_coordinates, x_coordinates = np.ogrid[: crop.shape[0], : crop.shape[1]]
    inside_coin = (
        (x_coordinates - center_x) ** 2 + (y_coordinates - center_y) ** 2
        <= (crop_radius * 0.9) ** 2
    )
    background_level = float(np.median(crop[inside_coin]))
    dark_text = (crop < background_level - 25) & inside_coin
    return _normalize_text_mask(dark_text)


@lru_cache(maxsize=1)
def _number_templates() -> dict[int, tuple[np.ndarray, ...]]:
    templates: dict[int, list[np.ndarray]] = {50: [], 100: [], 500: []}
    for denomination in templates:
        for font_scale in (0.8, 1.0, 1.2, 1.4):
            for thickness in (2, 3, 4):
                image = np.zeros((100, 240), dtype=np.uint8)
                cv2.putText(
                    image,
                    str(denomination),
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    255,
                    thickness,
                    cv2.LINE_AA,
                )
                _, binary = cv2.threshold(image, 100, 255, cv2.THRESH_BINARY)
                normalized = _normalize_text_mask(binary > 0)
                if normalized is not None:
                    templates[denomination].append(normalized)

    return {key: tuple(value) for key, value in templates.items()}


def _template_scores(text_mask: np.ndarray) -> dict[int, float]:
    scores = {}
    for denomination, templates in _number_templates().items():
        best_score = 0.0
        for template in templates:
            text_pixels = text_mask > 0
            template_pixels = template > 0
            union = np.logical_or(text_pixels, template_pixels).sum()
            if union == 0:
                continue
            intersection = np.logical_and(text_pixels, template_pixels).sum()
            best_score = max(best_score, float(intersection / union))
        scores[denomination] = best_score

    return scores


def _center_saturation(hsv: np.ndarray, candidate: CoinCandidate) -> float:
    crop_radius = max(3, round(candidate.radius * 0.5))
    left = max(0, candidate.center_x - crop_radius)
    right = min(hsv.shape[1], candidate.center_x + crop_radius + 1)
    top = max(0, candidate.center_y - crop_radius)
    bottom = min(hsv.shape[0], candidate.center_y + crop_radius + 1)
    crop = hsv[top:bottom, left:right]
    center_x = candidate.center_x - left
    center_y = candidate.center_y - top

    y_coordinates, x_coordinates = np.ogrid[: crop.shape[0], : crop.shape[1]]
    inside_coin = (
        (x_coordinates - center_x) ** 2 + (y_coordinates - center_y) ** 2
        <= (crop_radius * 0.9) ** 2
    )
    return float(np.median(crop[:, :, 1][inside_coin]))


def _measure_edge_radius(gray: np.ndarray, candidate: CoinCandidate) -> float:
    blurred_gray = cv2.GaussianBlur(gray, (3, 3), 0)
    angles = np.linspace(0, 2 * math.pi, 360, endpoint=False, dtype=np.float32)
    cosine = np.cos(angles)
    sine = np.sin(angles)
    best_radius = float(candidate.radius)
    best_score = -1.0

    first_radius = max(5, candidate.radius - 18)
    last_radius = candidate.radius + 18
    for radius in range(first_radius, last_radius + 1):
        inner_x = candidate.center_x + (radius - 2) * cosine
        inner_y = candidate.center_y + (radius - 2) * sine
        outer_x = candidate.center_x + (radius + 2) * cosine
        outer_y = candidate.center_y + (radius + 2) * sine
        inner = cv2.remap(
            blurred_gray,
            inner_x.reshape(1, -1),
            inner_y.reshape(1, -1),
            cv2.INTER_LINEAR,
        )[0]
        outer = cv2.remap(
            blurred_gray,
            outer_x.reshape(1, -1),
            outer_y.reshape(1, -1),
            cv2.INTER_LINEAR,
        )[0]
        score = float(np.mean(np.abs(inner.astype(float) - outer.astype(float))))
        if score > best_score:
            best_radius = float(radius)
            best_score = score

    return best_radius


def _calibrated_suggestion(
    gray: np.ndarray,
    candidate: CoinCandidate,
    possible_denominations: list[int],
    pixels_per_mm: float,
) -> int | None:
    measured_radius = _measure_edge_radius(gray, candidate)
    distances = sorted(
        (
            abs(measured_radius - _DIAMETERS_MM[denomination] * pixels_per_mm / 2),
            denomination,
        )
        for denomination in possible_denominations
    )
    if len(distances) == 1:
        return distances[0][1]

    nearest_distance, nearest_denomination = distances[0]
    second_distance = distances[1][0]
    if (
        nearest_distance <= pixels_per_mm
        and second_distance - nearest_distance >= pixels_per_mm * 0.5
    ):
        return nearest_denomination

    return None


def classify_coin_candidates(
    image: np.ndarray,
    candidates: list[CoinCandidate],
    pixels_per_mm: float | None = None,
) -> list[CoinClassification]:
    """동전 후보를 분류하고 근거가 약한 결과는 확정하지 않는다."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("이미지가 비어 있거나 올바른 이미지 배열이 아닙니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀 형식은 uint8이어야 합니다.")
    if min(image.shape[:2]) < 5:
        raise ValueError("이미지의 가로와 세로는 각각 5픽셀 이상이어야 합니다.")
    if pixels_per_mm is not None and (
        not math.isfinite(pixels_per_mm) or pixels_per_mm <= 0
    ):
        raise ValueError("픽셀/mm 보정값은 0보다 커야 합니다.")

    if image.ndim == 2:
        gray = image
        hsv = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    elif image.ndim == 3 and image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    else:
        raise ValueError("이미지는 그레이스케일, BGR 또는 BGRA 형식이어야 합니다.")

    results = []
    for candidate in candidates:
        if _center_saturation(hsv, candidate) >= 50:
            results.append(
                CoinClassification(
                    candidate=candidate,
                    denomination=10,
                    suggested_denomination=10,
                    is_certain=True,
                    reason="동전 중심부의 구리색 특징",
                )
            )
            continue

        text_mask = _extract_center_text(gray, candidate)
        if text_mask is None:
            results.append(
                CoinClassification(
                    candidate=candidate,
                    denomination=None,
                    suggested_denomination=None,
                    is_certain=False,
                    reason="동전 숫자 영역을 찾지 못함",
                )
            )
            continue

        scores = _template_scores(text_mask)
        ranked_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        suggested_denomination, best_score = ranked_scores[0]
        second_score = ranked_scores[1][1]
        score_margin = best_score - second_score

        if best_score >= _TEXT_SCORE_MINIMUM and score_margin >= _TEXT_SCORE_MARGIN:
            results.append(
                CoinClassification(
                    candidate=candidate,
                    denomination=suggested_denomination,
                    suggested_denomination=suggested_denomination,
                    is_certain=True,
                    reason="중앙 숫자 모양 템플릿 비교",
                )
            )
            continue

        calibrated_suggestion = None
        if pixels_per_mm is not None and best_score >= 0.35:
            possible_denominations = [suggested_denomination, ranked_scores[1][0]]
            calibrated_suggestion = _calibrated_suggestion(
                gray,
                candidate,
                possible_denominations,
                pixels_per_mm,
            )

        if calibrated_suggestion is not None:
            results.append(
                CoinClassification(
                    candidate=candidate,
                    denomination=calibrated_suggestion,
                    suggested_denomination=calibrated_suggestion,
                    is_certain=True,
                    reason="숫자 모양과 보정된 지름 특징",
                )
            )
        else:
            results.append(
                CoinClassification(
                    candidate=candidate,
                    denomination=None,
                    suggested_denomination=suggested_denomination,
                    is_certain=False,
                    reason="숫자 모양 또는 촬영 배율이 불확실함",
                )
            )

    return results
