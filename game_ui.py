"""틀린 그림 찾기 게임의 Streamlit UI."""

import math
import time

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from coin_pipeline import to_display_image
from diff_detection import (
    DifferenceAnalysis,
    DifferenceRegion,
    ImageAlignmentError,
    detect_difference_regions,
)
from game_logic import (
    find_clicked_region,
    map_display_click_to_original,
    seconds_remaining,
)
from sample_data import get_sample_images_dir


_PAIR_NAMES = ("diff_01", "diff_02")
_GAME_DURATION_SECONDS = 60


def _load_pair_images(pair_name: str) -> tuple[np.ndarray, np.ndarray]:
    diff_dir = get_sample_images_dir() / "diff"
    image_a_path = diff_dir / f"{pair_name}_a.png"
    image_b_path = diff_dir / f"{pair_name}_b.png"
    image_a = cv2.imread(str(image_a_path), cv2.IMREAD_COLOR)
    image_b = cv2.imread(str(image_b_path), cv2.IMREAD_COLOR)
    if image_a is None:
        raise ValueError(f"사진 A를 읽을 수 없습니다: {image_a_path}")
    if image_b is None:
        raise ValueError(f"사진 B를 읽을 수 없습니다: {image_b_path}")
    return image_a, image_b


def _reset_game_state(pair_name: str) -> None:
    st.session_state.game_pair = pair_name
    st.session_state.game_status = "ready"
    st.session_state.game_started_at = None
    st.session_state.game_found_regions = []
    st.session_state.game_feedback = None
    st.session_state.game_error = None
    st.session_state.game_last_click_time = None
    st.session_state.game_round = 0


def _start_game(pair_name: str) -> None:
    st.session_state.game_pair = pair_name
    st.session_state.game_status = "playing"
    st.session_state.game_started_at = time.monotonic()
    st.session_state.game_found_regions = []
    st.session_state.game_feedback = None
    st.session_state.game_error = None
    st.session_state.game_last_click_time = None
    st.session_state.game_round += 1


def _handle_click(
    click_event: object,
    image_a: np.ndarray,
    analysis: DifferenceAnalysis,
) -> None:
    if click_event is None or st.session_state.game_status != "playing":
        return
    if not isinstance(click_event, dict):
        st.session_state.game_error = "클릭 좌표를 읽을 수 없습니다."
        return

    click_time = click_event.get("unix_time")
    if not isinstance(click_time, (int, float)) or not math.isfinite(float(click_time)):
        st.session_state.game_error = "클릭 시간 정보가 올바르지 않습니다."
        return
    if click_time == st.session_state.game_last_click_time:
        return
    st.session_state.game_last_click_time = click_time
    st.session_state.game_error = None

    remaining = seconds_remaining(
        st.session_state.game_started_at,
        time.monotonic(),
        _GAME_DURATION_SECONDS,
    )
    if remaining == 0:
        st.session_state.game_status = "timeout"
        return

    try:
        original_x, original_y = map_display_click_to_original(
            x=float(click_event["x"]),
            y=float(click_event["y"]),
            display_width=float(click_event["width"]),
            display_height=float(click_event["height"]),
            image_width=image_a.shape[1],
            image_height=image_a.shape[0],
        )
    except (KeyError, TypeError, ValueError) as error:
        st.session_state.game_error = f"클릭 위치를 변환하지 못했습니다: {error}"
        return

    region_index = find_clicked_region(
        analysis.regions,
        original_x,
        original_y,
    )
    if region_index is None:
        st.session_state.game_feedback = ("warning", "틀렸어요. 다른 곳을 찾아보세요.")
        return

    found_regions = st.session_state.game_found_regions
    if region_index in found_regions:
        st.session_state.game_feedback = (
            "info",
            "이미 찾은 차이입니다. 점수는 중복으로 올라가지 않습니다.",
        )
        return

    found_regions.append(region_index)
    st.session_state.game_feedback = (
        "success",
        f"정답입니다! ({len(found_regions)}/{len(analysis.regions)})",
    )
    if len(found_regions) == len(analysis.regions):
        st.session_state.game_status = "won"


def render_game_ui() -> None:
    """예제 쌍 선택, 60초 타이머, A 이미지 클릭 게임을 표시한다."""
    selected_pair = st.selectbox(
        "게임 예제",
        _PAIR_NAMES,
        format_func=lambda pair_name: pair_name.replace("_", " ").upper(),
        key="game_pair_select",
    )
    if st.session_state.get("game_pair") != selected_pair:
        _reset_game_state(selected_pair)

    try:
        image_a, image_b = _load_pair_images(selected_pair)
        analysis = detect_difference_regions(image_a, image_b)
    except ImageAlignmentError as error:
        st.error(f"이미지 정렬에 실패해 게임을 시작할 수 없습니다: {error}")
        return
    except FileNotFoundError as error:
        st.error(str(error))
        return
    except ValueError as error:
        st.error(f"게임 예제를 읽거나 분석하지 못했습니다: {error}")
        return

    if not analysis.regions:
        st.error("차이 영역을 찾지 못해 게임을 시작할 수 없습니다.")
        return

    game_status = st.session_state.game_status
    button_label = "다시 시작" if game_status != "ready" else "게임 시작"
    if st.button(button_label, type="primary", key="game_start_button"):
        _start_game(selected_pair)
        st.rerun()

    st.caption("제한 시간은 60초입니다. A 사진에서 다른 곳을 클릭하세요.")

    @st.fragment(run_every=1)
    def render_countdown() -> None:
        status = st.session_state.game_status
        if status == "ready":
            st.metric("남은 시간", f"{_GAME_DURATION_SECONDS}초")
            return
        if status == "won":
            st.metric("남은 시간", "완료")
            return
        if status == "timeout":
            remaining = 0
        else:
            remaining = seconds_remaining(
                st.session_state.game_started_at,
                time.monotonic(),
                _GAME_DURATION_SECONDS,
            )
            if remaining == 0:
                st.session_state.game_status = "timeout"
        st.metric("남은 시간", f"{remaining}초")
        if st.session_state.game_status == "timeout":
            st.warning("시간이 끝났습니다.")

    render_countdown()

    image_a_rgb = to_display_image(image_a)
    image_b_rgb = to_display_image(image_b)
    left_column, right_column = st.columns(2)
    with left_column:
        if st.session_state.game_status == "playing":
            click_event = streamlit_image_coordinates(
                image_a_rgb,
                width="stretch",
                key=(
                    f"game_click_{selected_pair}_"
                    f"{st.session_state.game_round}"
                ),
                cursor="crosshair",
            )
            _handle_click(click_event, image_a, analysis)
        else:
            st.image(image_a_rgb, caption="A — 클릭할 수 있는 사진", width="stretch")
    with right_column:
        st.image(image_b_rgb, caption="B", width="stretch")

    st.write(f"찾은 차이: {len(st.session_state.game_found_regions)}/{len(analysis.regions)}")
    if st.session_state.game_error:
        st.error(st.session_state.game_error)
    feedback = st.session_state.game_feedback
    if feedback is not None:
        message_type, message = feedback
        if message_type == "success":
            st.success(message)
        elif message_type == "warning":
            st.warning(message)
        else:
            st.info(message)

    if st.session_state.game_status == "won":
        st.success("모든 차이를 찾았습니다!")
    elif st.session_state.game_status == "timeout":
        st.info("게임이 종료되었습니다. 다시 시작해 도전할 수 있습니다.")
