"""두 이미지 정렬과 차이 영역 검출을 수행한다."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


_MIN_ALIGNMENT_SCORE = 0.75
_DIFFERENCE_THRESHOLD = 30
_MINIMUM_REGION_AREA = 100
_MAXIMUM_REGION_AREA_RATIO = 0.08


class ImageAlignmentError(ValueError):
    """이미지 쌍을 신뢰할 수 있게 정렬하지 못한 경우."""


@dataclass(frozen=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2

    def contains_center(self, other: "DifferenceRegion") -> bool:
        return (
            self.x <= other.center_x < self.x + self.width
            and self.y <= other.center_y < self.y + self.height
        )


@dataclass(frozen=True)
class DifferenceAnalysis:
    regions: tuple[DifferenceRegion, ...]
    aligned_b: np.ndarray
    difference_mask: np.ndarray
    alignment_score: float
    warp_matrix: np.ndarray


@dataclass(frozen=True)
class RegionComparison:
    matched_pairs: tuple[tuple[int, int], ...]
    unmatched_detections: tuple[int, ...]
    unmatched_answers: tuple[int, ...]

    @property
    def is_complete(self) -> bool:
        return not self.unmatched_detections and not self.unmatched_answers


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("이미지가 비어 있거나 올바른 이미지 배열이 아닙니다.")
    if image.dtype != np.uint8:
        raise ValueError("이미지 픽셀 형식은 uint8이어야 합니다.")
    if image.ndim not in (2, 3):
        raise ValueError("이미지는 그레이스케일 또는 BGR 형식이어야 합니다.")
    if min(image.shape[:2]) < 5:
        raise ValueError("이미지의 가로와 세로는 각각 5픽셀 이상이어야 합니다.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("이미지는 그레이스케일 또는 BGR 형식이어야 합니다.")


def _validate_alignment(warp_matrix: np.ndarray, width: int, height: int) -> None:
    linear_transform = warp_matrix[:, :2]
    scales = np.linalg.svd(linear_transform, compute_uv=False)
    rotation_degrees = math.degrees(
        math.atan2(float(warp_matrix[1, 0]), float(warp_matrix[0, 0]))
    )
    translation_x = abs(float(warp_matrix[0, 2]))
    translation_y = abs(float(warp_matrix[1, 2]))

    if (
        float(scales.min()) < 0.9
        or float(scales.max()) > 1.1
        or abs(rotation_degrees) > 5
        or translation_x > width * 0.1
        or translation_y > height * 0.1
        or float(np.linalg.det(linear_transform)) <= 0
    ):
        raise ImageAlignmentError("이미지 이동·회전이 보정 허용 범위를 벗어났습니다.")


def _align_image_b(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    gray_a = _validate_image(image_a)
    gray_b = _validate_image(image_b)
    if gray_a.shape != gray_b.shape:
        raise ImageAlignmentError("두 이미지의 크기가 달라 정렬할 수 없습니다.")

    width = image_a.shape[1]
    height = image_a.shape[0]
    blurred_a = cv2.GaussianBlur(gray_a, (5, 5), 0)
    blurred_b = cv2.GaussianBlur(gray_b, (5, 5), 0)
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        1000,
        1e-7,
    )

    try:
        score, warp_matrix = cv2.findTransformECC(
            blurred_a,
            blurred_b,
            warp_matrix,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ImageAlignmentError(
            "영상 정렬에 실패했습니다. 두 이미지의 공통된 배경을 확인하세요."
        ) from error

    if score < _MIN_ALIGNMENT_SCORE:
        raise ImageAlignmentError(
            f"영상 정렬 신뢰도가 낮습니다: {score:.3f}"
        )
    _validate_alignment(warp_matrix, width, height)

    aligned_b = cv2.warpAffine(
        image_b,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_pixels = cv2.warpAffine(
        np.full(gray_b.shape, 255, dtype=np.uint8),
        warp_matrix,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid_pixels = cv2.erode(valid_pixels, np.ones((3, 3), dtype=np.uint8))
    return aligned_b, valid_pixels, float(score), warp_matrix


def detect_difference_regions(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> DifferenceAnalysis:
    """B를 A에 affine 정렬한 뒤 작은 차이 영역의 경계 상자를 반환한다."""
    gray_a = _validate_image(image_a)
    gray_b = _validate_image(image_b)
    if gray_a.shape != gray_b.shape:
        raise ImageAlignmentError("두 이미지의 크기가 달라 정렬할 수 없습니다.")

    image_a_bgr = (
        cv2.cvtColor(image_a, cv2.COLOR_GRAY2BGR)
        if image_a.ndim == 2
        else image_a
    )
    image_b_bgr = (
        cv2.cvtColor(image_b, cv2.COLOR_GRAY2BGR)
        if image_b.ndim == 2
        else image_b
    )
    aligned_b, valid_pixels, score, warp_matrix = _align_image_b(
        image_a_bgr,
        image_b_bgr,
    )
    color_difference = cv2.absdiff(image_a_bgr, aligned_b)
    difference_strength = np.max(color_difference, axis=2)
    difference_mask = cv2.threshold(
        difference_strength,
        _DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )[1]
    difference_mask[valid_pixels == 0] = 0
    difference_mask = cv2.morphologyEx(
        difference_mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )

    image_height, image_width = gray_a.shape
    image_area = image_height * image_width
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        difference_mask,
        connectivity=8,
    )
    regions = []
    for component_index in range(1, component_count):
        x, y, width, height, area = map(int, stats[component_index])
        touches_border = (
            x <= 2
            or y <= 2
            or x + width >= image_width - 2
            or y + height >= image_height - 2
        )
        if (
            area < _MINIMUM_REGION_AREA
            or area > image_area * _MAXIMUM_REGION_AREA_RATIO
            or touches_border
        ):
            continue
        regions.append(
            DifferenceRegion(
                x=x,
                y=y,
                width=width,
                height=height,
            )
        )

    regions.sort(key=lambda region: (region.y, region.x))
    return DifferenceAnalysis(
        regions=tuple(regions),
        aligned_b=aligned_b,
        difference_mask=difference_mask,
        alignment_score=score,
        warp_matrix=warp_matrix.copy(),
    )


def compare_regions(
    detected_regions: tuple[DifferenceRegion, ...],
    expected_regions: tuple[DifferenceRegion, ...],
) -> RegionComparison:
    """검출 상자 중심과 정답 상자를 일대일로 비교한다."""
    unmatched_answers = set(range(len(expected_regions)))
    matched_pairs = []
    unmatched_detections = []

    for detection_index, detected_region in enumerate(detected_regions):
        containing_answers = [
            answer_index
            for answer_index in unmatched_answers
            if expected_regions[answer_index].contains_center(detected_region)
        ]
        if not containing_answers:
            unmatched_detections.append(detection_index)
            continue

        matched_answer = min(
            containing_answers,
            key=lambda index: (
                expected_regions[index].width * expected_regions[index].height,
                index,
            ),
        )
        unmatched_answers.remove(matched_answer)
        matched_pairs.append((detection_index, matched_answer))

    return RegionComparison(
        matched_pairs=tuple(matched_pairs),
        unmatched_detections=tuple(unmatched_detections),
        unmatched_answers=tuple(sorted(unmatched_answers)),
    )
