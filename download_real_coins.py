"""명시적으로 실행할 때 공개 라이선스 동전 참고 사진을 내려받는다."""

import csv
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

from coin_pipeline import decode_image_bytes
from sample_data import get_sample_images_dir


_SOURCES = (
    {
        "file": "korean_100_won_2003_cc0.png",
        "source_page_url": "https://commons.wikimedia.org/w/index.php?curid=164957881",
        "download_url": (
            "https://upload.wikimedia.org/wikipedia/commons/b/b9/"
            "%E0%B9%80%E0%B8%AB%E0%B8%A3%E0%B8%B5%E0%B8%A2%E0%B8%8D_100_"
            "%E0%B8%A7%E0%B8%AD%E0%B8%99_%E0%B8%9B%E0%B8%A3%E0%B8%B0%E0%B9%80"
            "%E0%B8%97%E0%B8%A8%E0%B9%80%E0%B8%81%E0%B8%B2%E0%B8%AB%E0%B8%A5"
            "%E0%B8%B5_%E0%B8%9B%E0%B8%B5%E0%B8%84.%E0%B8%A8._2003.png"
        ),
        "author": "History012",
        "license": "CC0 1.0 Universal",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "History012; CC0 1.0 (attribution is not required).",
        "note": "100원 동전 사진. 한국은행의 동전 도안 재현 지침도 적용됨.",
    },
    {
        "file": "korean_500_won_with_500_yen_cc_by_sa.jpg",
        "source_page_url": "https://commons.wikimedia.org/w/index.php?curid=95760361",
        "download_url": (
            "https://upload.wikimedia.org/wikipedia/commons/0/03/"
            "500_yen_next_to_500_South_Korean_won_coin.jpg"
        ),
        "author": "Knowledgekid87",
        "license": "CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "attribution": (
            "Photo by Knowledgekid87, '500 yen next to 500 South Korean won "
            "coin.jpg', CC BY-SA 4.0."
        ),
        "note": (
            "한국 500원 동전 1개와 일본 500엔 동전이 함께 있음. "
            "한국 동전 정답에는 500원만 포함."
        ),
    },
)
_SOURCE_FIELDS = (
    "file",
    "source_page_url",
    "download_url",
    "author",
    "license",
    "license_url",
    "attribution",
    "sha256",
    "note",
)
_COIN_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png"}


def _download_image(source: dict[str, str]) -> bytes:
    request = Request(
        source["download_url"],
        headers={"User-Agent": "coin-project-local-dataset/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        content_type = response.headers.get_content_type()
        if content_type not in _COIN_IMAGE_CONTENT_TYPES:
            raise ValueError(
                f"이미지 응답 형식이 아닙니다: {source['file']} ({content_type})"
            )
        image_bytes = response.read()

    if not image_bytes:
        raise ValueError(f"다운로드한 이미지가 비어 있습니다: {source['file']}")

    decode_image_bytes(image_bytes)
    return image_bytes


def download_real_coin_images() -> Path:
    """검증된 출처의 이미지를 저장하고 출처·해시 메타데이터를 기록한다."""
    data_directory = get_sample_images_dir() / "real_coins"
    data_directory.mkdir(parents=True, exist_ok=True)

    output_paths = [data_directory / source["file"] for source in _SOURCES]
    sources_path = data_directory / "sources.csv"
    existing_paths = [path for path in output_paths + [sources_path] if path.exists()]
    if existing_paths:
        existing_names = ", ".join(path.name for path in existing_paths)
        raise FileExistsError(
            "기존 데이터 파일을 덮어쓰지 않습니다. 이미 존재함: " + existing_names
        )

    downloaded = [
        (source, _download_image(source)) for source in _SOURCES
    ]

    source_rows = []
    for (source, image_bytes), output_path in zip(downloaded, output_paths):
        output_path.write_bytes(image_bytes)
        source_rows.append(
            {
                **source,
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
            }
        )

    with sources_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=_SOURCE_FIELDS)
        writer.writeheader()
        writer.writerows(source_rows)

    for source_row in source_rows:
        print(f"저장 완료: {source_row['file']} (SHA-256 {source_row['sha256']})")
    print(f"출처 정보 저장 완료: {sources_path}")
    return data_directory


if __name__ == "__main__":
    download_real_coin_images()
