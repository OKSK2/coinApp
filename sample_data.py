"""프로젝트 샘플 이미지 폴더 위치를 찾는다."""

from pathlib import Path


def get_sample_images_dir() -> Path:
    project_dir = Path(__file__).resolve().parent
    workspace_dir = project_dir.parent
    candidate_directories = (
        workspace_dir / "sample_images",
        project_dir / "sample_images",
        workspace_dir / "mount" / "src" / "sample_images",
    )

    for candidate_directory in candidate_directories:
        if candidate_directory.is_dir():
            return candidate_directory

    checked_directories = ", ".join(str(path) for path in candidate_directories)
    raise FileNotFoundError(
        f"샘플 이미지 폴더를 찾을 수 없습니다. 확인한 경로: {checked_directories}"
    )
