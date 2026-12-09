"""한국 동전 인식 Streamlit 앱."""

import csv
from pathlib import Path

import streamlit as st

from coin_pipeline import analyze_coin_image, decode_image_bytes, to_display_image
from game_ui import render_game_ui
from sample_data import get_sample_images_dir


SAMPLE_PIXELS_PER_MM = 9


def _load_real_sample_source(sample_dir: Path, file_name: str) -> dict[str, str]:
    sources_path = sample_dir / "sources.csv"
    required_fields = (
        "author",
        "license",
        "source_page_url",
        "license_url",
        "attribution",
    )
    with sources_path.open(encoding="utf-8-sig", newline="") as source_file:
        for row in csv.DictReader(source_file):
            if row.get("file") != file_name:
                continue

            source = {
                field: (row.get(field) or "").strip()
                for field in required_fields
            }
            missing_fields = [
                field for field, value in source.items() if not value
            ]
            if missing_fields:
                missing = ", ".join(missing_fields)
                raise ValueError(
                    f"{sources_path}에서 {file_name}의 출처 정보가 비어 있습니다: {missing}"
                )
            source["note"] = (row.get("note") or "").strip()
            return source

    raise ValueError(f"{sources_path}에서 {file_name}의 출처 정보를 찾지 못했습니다.")


def render_coin_recognition() -> None:
    st.subheader("한국 동전 인식")
    st.write("동전 사진을 선택하면 10원·50원·100원·500원 동전을 찾아 합계를 계산합니다.")
    st.caption("사진은 이 앱의 실행 환경에서 메모리로 처리하며 파일로 저장하지 않습니다.")

    input_mode = st.radio(
        "사진 가져오기",
        ("예제", "실제 사진 시연", "파일 업로드", "카메라"),
        horizontal=True,
        key="coin_input_mode",
    )

    image_bytes: bytes
    image_label: str
    pixels_per_mm: float | None

    if input_mode in ("예제", "실제 사진 시연"):
        is_real_sample = input_mode == "실제 사진 시연"
        sample_folder = "real_coins" if is_real_sample else "coins"
        try:
            sample_dir = get_sample_images_dir() / sample_folder
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()

        if not sample_dir.is_dir():
            st.error(f"사진 예제 폴더를 찾을 수 없습니다: {sample_dir}")
            st.stop()

        supported_extensions = {".png", ".jpg", ".jpeg"}
        try:
            sample_files = sorted(
                path
                for path in sample_dir.iterdir()
                if path.is_file() and path.suffix.lower() in supported_extensions
            )
        except OSError as error:
            st.error(f"사진 예제 폴더를 읽지 못했습니다: {error}")
            st.stop()
        if not sample_files:
            st.error(f"사진 예제 폴더에 PNG/JPEG 파일이 없습니다: {sample_dir}")
            st.stop()

        selected_file = st.selectbox(
            "실제 사진 예제" if is_real_sample else "합성 예제 이미지",
            sample_files,
            format_func=lambda path: path.stem,
            key="real_coin_sample_image" if is_real_sample else "coin_sample_image",
        )
        try:
            image_bytes = selected_file.read_bytes()
        except OSError as error:
            st.error(f"예제 사진을 읽지 못했습니다: {error}")
            st.stop()
        if is_real_sample:
            image_label = f"실제 사진 시연: {selected_file.name}"
            pixels_per_mm = None
            st.info(
                "실제 사진 시연용입니다. 인식 정확도는 검증되지 않았으며 "
                "결과는 참고용으로만 확인해 주세요."
            )
            try:
                source = _load_real_sample_source(sample_dir, selected_file.name)
            except (OSError, ValueError) as error:
                st.error(f"실제 사진 출처 정보를 읽지 못했습니다: {error}")
                st.stop()
            st.caption(f"저작자: {source['author']} · 라이선스: {source['license']}")
            st.caption(source["attribution"])
            st.markdown(
                f"[원본 출처]({source['source_page_url']}) · "
                f"[라이선스]({source['license_url']})"
            )
            if source["note"]:
                st.caption(source["note"])
        else:
            image_label = f"예제: {selected_file.name}"
            pixels_per_mm = SAMPLE_PIXELS_PER_MM
    elif input_mode == "파일 업로드":
        uploaded_file = st.file_uploader(
            "동전 사진 선택",
            type=("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"),
            key="coin_upload",
        )
        if uploaded_file is None:
            st.info("분석할 사진을 업로드해 주세요.")
            st.stop()
        image_bytes = uploaded_file.getvalue()
        image_label = f"업로드: {uploaded_file.name}"
        pixels_per_mm = None
    else:
        camera_image = st.camera_input("동전 사진 촬영", key="coin_camera")
        if camera_image is None:
            st.info("카메라를 허용하고 동전 사진을 촬영해 주세요.")
            st.stop()
        image_bytes = camera_image.getvalue()
        image_label = "카메라 사진"
        pixels_per_mm = None

    try:
        image = decode_image_bytes(image_bytes)
        analysis = analyze_coin_image(image, pixels_per_mm=pixels_per_mm)
    except ValueError as error:
        st.error(f"사진을 분석하지 못했습니다: {error}")
        st.stop()

    st.write(image_label)
    original_column, result_column = st.columns(2)
    with original_column:
        st.image(to_display_image(image), caption="원본 사진", width="stretch")
    with result_column:
        st.image(
            to_display_image(analysis.annotated_image),
            caption="검출된 동전 후보",
            width="stretch",
        )

    if not analysis.candidates:
        st.warning("동전 후보를 찾지 못했습니다. 동전이 잘 보이도록 사진을 다시 선택해 주세요.")

    st.subheader("인식 결과")
    count_columns = st.columns(5)
    count_columns[0].metric("10원", analysis.summary.counts.n_10)
    count_columns[1].metric("50원", analysis.summary.counts.n_50)
    count_columns[2].metric("100원", analysis.summary.counts.n_100)
    count_columns[3].metric("500원", analysis.summary.counts.n_500)

    if analysis.summary.total_won is None:
        count_columns[4].metric("총액", "미확정")
        st.warning(
            f"불확실한 후보가 {analysis.summary.uncertain_count}개 있어 총액을 확정하지 않았습니다."
        )
        uncertain_results = [
            result for result in analysis.classifications if not result.is_certain
        ]
        with st.expander("불확실한 후보 확인"):
            for index, result in enumerate(uncertain_results, start=1):
                suggestion = (
                    f" {result.suggested_denomination}원 후보"
                    if result.suggested_denomination is not None
                    else ""
                )
                st.write(f"{index}.{suggestion} — {result.reason}")
    else:
        count_columns[4].metric("총액", f"{analysis.summary.total_won}원")

    if input_mode in ("파일 업로드", "카메라"):
        st.caption("업로드·카메라 사진은 실제 촬영 배율을 알 수 없어 지름 보정을 적용하지 않습니다.")


st.set_page_config(page_title="한국 동전 인식 게임", page_icon="🪙", layout="wide")
st.title("한국 동전 인식 및 틀린 그림 찾기")

coin_tab, game_tab = st.tabs(
    ("동전 인식", "틀린 그림 찾기"),
    on_change="rerun",
)
if coin_tab.open:
    render_coin_recognition()
if game_tab.open:
    render_game_ui()
