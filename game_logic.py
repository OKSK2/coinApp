"""틀린 그림 찾기의 좌표 변환과 시간 계산."""

import math

from diff_detection import DifferenceRegion


def map_display_click_to_original(
    x: float,
    y: float,
    display_width: float,
    display_height: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float]:
    """표시 이미지 기준 클릭 좌표를 원본 픽셀 좌표로 변환한다."""
    values = (x, y, display_width, display_height, image_width, image_height)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("클릭 좌표와 이미지 크기는 유한한 숫자여야 합니다.")
    if display_width <= 0 or display_height <= 0:
        raise ValueError("화면에 표시된 이미지 크기가 올바르지 않습니다.")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("원본 이미지 크기가 올바르지 않습니다.")
    if not 0 <= x < display_width or not 0 <= y < display_height:
        raise ValueError("클릭 위치가 표시 이미지 범위를 벗어났습니다.")

    original_x = x * image_width / display_width
    original_y = y * image_height / display_height
    return original_x, original_y


def find_clicked_region(
    regions: tuple[DifferenceRegion, ...],
    x: float,
    y: float,
) -> int | None:
    """원본 좌표가 포함되는 첫 차이 영역의 인덱스를 반환한다."""
    for index, region in enumerate(regions):
        if (
            region.x <= x < region.x + region.width
            and region.y <= y < region.y + region.height
        ):
            return index
    return None


def seconds_remaining(
    started_at: float,
    current_time: float,
    duration_seconds: int,
) -> int:
    """게임 시작 시각을 기준으로 남은 초를 계산한다."""
    if not math.isfinite(started_at) or not math.isfinite(current_time):
        raise ValueError("게임 시간 값은 유한한 숫자여야 합니다.")
    if duration_seconds <= 0:
        raise ValueError("게임 제한 시간은 0보다 커야 합니다.")
    return min(
        duration_seconds,
        max(0, math.ceil(duration_seconds - (current_time - started_at))),
    )
