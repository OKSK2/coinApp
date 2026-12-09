"""동전 종류 분류와 분리된 원형 후보 검출 기능."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class CoinCandidate:
    """이미지에서 찾은 동전 후보의 중심과 반지름(픽셀)."""

    center_x: int
    center_y: int
    radius: int
    source: str


def _prepare_image(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("이미지가 비어 있거나 올바른 이미지 배열이 아닙니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀 형식은 uint8이어야 합니다.")
    if min(image.shape[:2]) < 5:
        raise ValueError("이미지의 가로와 세로는 각각 5픽셀 이상이어야 합니다.")

    if image.ndim == 2:
        gray = image
        display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        display_image = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        display_image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(display_image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("이미지는 그레이스케일, BGR 또는 BGRA 형식이어야 합니다.")

    return gray, display_image


def _find_hough_candidates(
    blurred_gray: np.ndarray,
    minimum_radius: int,
    maximum_radius: int,
    minimum_distance: int,
) -> list[CoinCandidate]:
    circles = cv2.HoughCircles(
        blurred_gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=minimum_distance,
        param1=100,
        param2=32,
        minRadius=minimum_radius,
        maxRadius=maximum_radius,
    )
    if circles is None:
        return []

    return [
        CoinCandidate(
            center_x=int(round(float(x))),
            center_y=int(round(float(y))),
            radius=int(round(float(radius))),
            source="hough",
        )
        for x, y, radius in circles[0]
    ]


def _find_contour_candidates(
    gray: np.ndarray,
    minimum_radius: int,
    maximum_radius: int,
) -> list[CoinCandidate]:
    blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    border_pixels = np.concatenate(
        (blurred_gray[0, :], blurred_gray[-1, :], blurred_gray[:, 0], blurred_gray[:, -1])
    )
    threshold_mode = (
        cv2.THRESH_BINARY_INV
        if float(np.median(border_pixels)) > 127
        else cv2.THRESH_BINARY
    )
    _, binary = cv2.threshold(
        blurred_gray,
        0,
        255,
        threshold_mode + cv2.THRESH_OTSU,
    )
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    minimum_area = math.pi * minimum_radius**2 * 0.45
    maximum_area = math.pi * maximum_radius**2 * 1.4
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not minimum_area <= area <= maximum_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        circularity = 4 * math.pi * area / perimeter**2
        if circularity < 0.65:
            continue

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        if not minimum_radius <= radius <= maximum_radius:
            continue

        candidates.append(
            CoinCandidate(
                center_x=int(round(center_x)),
                center_y=int(round(center_y)),
                radius=int(round(radius)),
                source="contour",
            )
        )

    return candidates


def _remove_duplicate_candidates(
    candidates: list[CoinCandidate],
) -> list[CoinCandidate]:
    ordered_candidates = sorted(
        candidates,
        key=lambda candidate: (
            candidate.source != "hough",
            candidate.center_y,
            candidate.center_x,
        ),
    )
    unique_candidates = []

    for candidate in ordered_candidates:
        is_duplicate = False
        for existing in unique_candidates:
            distance = math.hypot(
                candidate.center_x - existing.center_x,
                candidate.center_y - existing.center_y,
            )
            duplicate_distance = max(
                12,
                min(candidate.radius, existing.radius) * 0.35,
            )
            if distance < duplicate_distance:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_candidates.append(candidate)

    return sorted(
        unique_candidates,
        key=lambda candidate: (candidate.center_y, candidate.center_x),
    )


def draw_coin_candidates(
    image: np.ndarray,
    candidates: list[CoinCandidate],
) -> np.ndarray:
    """원본을 보존하고 후보 원과 중심점을 그린 BGR 이미지 사본을 반환한다."""
    _, display_image = _prepare_image(image)
    return _draw_candidates(display_image, candidates)


def _draw_candidates(
    display_image: np.ndarray,
    candidates: list[CoinCandidate],
) -> np.ndarray:
    annotated_image = display_image.copy()
    for candidate in candidates:
        center = (candidate.center_x, candidate.center_y)
        cv2.circle(annotated_image, center, candidate.radius, (0, 200, 0), 3)
        cv2.circle(annotated_image, center, 4, (0, 0, 255), -1)

    return annotated_image


def detect_coin_candidates(
    image: np.ndarray,
) -> tuple[list[CoinCandidate], np.ndarray]:
    """BGR, BGRA 또는 그레이스케일 이미지에서 동전 원형 후보를 찾는다."""
    gray, display_image = _prepare_image(image)
    shorter_side = min(gray.shape)
    minimum_radius = max(3, round(shorter_side * 0.07))
    maximum_radius = max(minimum_radius + 1, round(shorter_side * 0.15))
    minimum_distance = max(10, round(shorter_side * 0.16))

    blurred_gray = cv2.medianBlur(gray, 5)
    candidates = _find_hough_candidates(
        blurred_gray,
        minimum_radius,
        maximum_radius,
        minimum_distance,
    )
    candidates.extend(
        _find_contour_candidates(
            gray,
            minimum_radius,
            maximum_radius,
        )
    )
    unique_candidates = _remove_duplicate_candidates(candidates)

    annotated_image = _draw_candidates(display_image, unique_candidates)
    return unique_candidates, annotated_image
