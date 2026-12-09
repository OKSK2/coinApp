"""동전 분류 결과의 개수·금액 계산과 CSV 정답 비교."""

import csv
from dataclasses import dataclass
from pathlib import Path

from coin_classification import CoinClassification


_DENOMINATIONS = (10, 50, 100, 500)
_CSV_COLUMNS = {"file", "n_10", "n_50", "n_100", "n_500", "count", "total_won"}


@dataclass(frozen=True)
class CoinCounts:
    n_10: int
    n_50: int
    n_100: int
    n_500: int

    @property
    def total_count(self) -> int:
        return self.n_10 + self.n_50 + self.n_100 + self.n_500

    def for_denomination(self, denomination: int) -> int:
        return {
            10: self.n_10,
            50: self.n_50,
            100: self.n_100,
            500: self.n_500,
        }[denomination]


@dataclass(frozen=True)
class CoinSummary:
    counts: CoinCounts
    total_won: int | None
    uncertain_count: int


@dataclass(frozen=True)
class CoinAnswer:
    file_name: str
    counts: CoinCounts
    total_count: int
    total_won: int


@dataclass(frozen=True)
class AnswerComparison:
    matches: bool
    differences: tuple[str, ...]


def _read_nonnegative_integer(
    row: dict[str, str],
    column: str,
    row_number: int,
) -> int:
    value = row.get(column, "").strip()
    try:
        number = int(value)
    except ValueError as error:
        raise ValueError(
            f"정답 CSV {row_number}행의 {column} 값이 정수가 아닙니다: {value!r}"
        ) from error

    if number < 0:
        raise ValueError(
            f"정답 CSV {row_number}행의 {column} 값은 음수일 수 없습니다."
        )
    return number


def load_coin_answers(csv_path: Path) -> dict[str, CoinAnswer]:
    """정답 CSV를 읽고 행마다 컬럼과 금액 산술을 검증한다."""
    answers = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"정답 CSV에 헤더가 없습니다: {csv_path}")

        missing_columns = _CSV_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"정답 CSV에 필요한 컬럼이 없습니다: {missing}")

        for row_number, row in enumerate(reader, start=2):
            file_name = row.get("file", "").strip()
            if not file_name:
                raise ValueError(f"정답 CSV {row_number}행의 file 값이 비어 있습니다.")
            if file_name in answers:
                raise ValueError(f"정답 CSV에 파일명이 중복되었습니다: {file_name}")

            counts = CoinCounts(
                n_10=_read_nonnegative_integer(row, "n_10", row_number),
                n_50=_read_nonnegative_integer(row, "n_50", row_number),
                n_100=_read_nonnegative_integer(row, "n_100", row_number),
                n_500=_read_nonnegative_integer(row, "n_500", row_number),
            )
            total_count = _read_nonnegative_integer(row, "count", row_number)
            total_won = _read_nonnegative_integer(row, "total_won", row_number)

            if counts.total_count != total_count:
                raise ValueError(
                    f"정답 CSV {row_number}행의 count가 종류별 개수 합과 다릅니다."
                )

            calculated_total = sum(
                counts.for_denomination(value) * value for value in _DENOMINATIONS
            )
            if calculated_total != total_won:
                raise ValueError(
                    f"정답 CSV {row_number}행의 total_won이 종류별 금액 합과 다릅니다."
                )

            answers[file_name] = CoinAnswer(
                file_name=file_name,
                counts=counts,
                total_count=total_count,
                total_won=total_won,
            )

    if not answers:
        raise ValueError(f"정답 CSV에 데이터 행이 없습니다: {csv_path}")
    return answers


def summarize_classifications(
    classifications: list[CoinClassification],
) -> CoinSummary:
    """확정된 분류만 집계하고 불확실 후보가 있으면 총액을 미확정으로 둔다."""
    counts = {denomination: 0 for denomination in _DENOMINATIONS}
    uncertain_count = 0

    for result in classifications:
        if not result.is_certain or result.denomination is None:
            uncertain_count += 1
            continue
        if result.denomination not in counts:
            raise ValueError(
                f"지원하지 않는 동전 종류입니다: {result.denomination}"
            )
        counts[result.denomination] += 1

    coin_counts = CoinCounts(
        n_10=counts[10],
        n_50=counts[50],
        n_100=counts[100],
        n_500=counts[500],
    )
    total_won = (
        sum(coin_counts.for_denomination(value) * value for value in _DENOMINATIONS)
        if uncertain_count == 0
        else None
    )
    return CoinSummary(
        counts=coin_counts,
        total_won=total_won,
        uncertain_count=uncertain_count,
    )


def compare_to_answer(
    summary: CoinSummary,
    answer: CoinAnswer,
) -> AnswerComparison:
    differences = []
    for denomination in _DENOMINATIONS:
        actual = summary.counts.for_denomination(denomination)
        expected = answer.counts.for_denomination(denomination)
        if actual != expected:
            differences.append(
                f"{denomination}원 개수: 인식 {actual}, 정답 {expected}"
            )

    if summary.counts.total_count != answer.total_count:
        differences.append(
            f"전체 개수: 인식 {summary.counts.total_count}, 정답 {answer.total_count}"
        )
    if summary.total_won is None:
        differences.append(
            f"총액 미확정: 불확실한 후보 {summary.uncertain_count}개"
        )
    elif summary.total_won != answer.total_won:
        differences.append(
            f"총액: 인식 {summary.total_won}원, 정답 {answer.total_won}원"
        )

    return AnswerComparison(
        matches=not differences,
        differences=tuple(differences),
    )
