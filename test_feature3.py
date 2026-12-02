"""실제 저장 모델을 사용해 세 가지 CLI 기능을 검증한다."""

import subprocess
import sys
import unittest
from pathlib import Path

import app


PROJECT_DIR = Path(__file__).resolve().parent
APP_PATH = PROJECT_DIR / "app.py"
TRANSCRIPT_PATH = PROJECT_DIR / "results" / "feature3_test.txt"
TEST_TIMEOUT_SECONDS = 20
COMMON_BODY = ["male", "30", "170", "65"]


def feature3_input(
    conditions: list[tuple[int, int]],
) -> list[str]:
    """메뉴 3의 공통 신체 정보와 운동 조건을 실제 CLI 입력 순서로 만든다."""
    values = ["3", *COMMON_BODY, str(len(conditions))]
    for duration, heart_rate in conditions:
        values.extend([str(duration), str(heart_rate)])
    values.append("0")
    return values


class FeatureThreeCLITests(unittest.TestCase):
    """각 기능을 별도 CLI 프로세스에서 실행하고 결과를 기록한다."""

    records: list[str] = []
    model = None

    @classmethod
    def setUpClass(cls) -> None:
        # 기대 출력은 학습된 실제 Pipeline의 예측을 기준으로 계산한다.
        cls.model, _ = app.load_resources()
        cls.records = [
            "CalorieFit-AI 기능 3 CLI 테스트 기록",
            "=" * 44,
            f"각 CLI 실행 제한 시간: {TEST_TIMEOUT_SECONDS}초",
            "기존 저장 모델 Pipeline을 사용했습니다. 재학습이나 모델 파일 변경은 없습니다.",
            "",
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        passed = sum(record.startswith("[PASS]") for record in cls.records)
        failed = sum(record.startswith(("[FAIL]", "[TIMEOUT]")) for record in cls.records)
        cls.records.extend(
            [
                f"[요약] PASS 기록 {passed}건, FAIL/TIMEOUT 기록 {failed}건.",
                "",
            ]
        )
        lines: list[str] = []
        for record in cls.records:
            if record:
                lines.extend(line.rstrip() for line in record.splitlines())
            else:
                lines.append("")
        transcript = "\n".join(lines).rstrip() + "\n"
        TRANSCRIPT_PATH.write_text(
            transcript,
            encoding="utf-8",
        )

    def predict(self, duration: int, heart_rate: int) -> float:
        """고정한 공통 신체 정보와 조건 하나로 저장 모델의 예측을 구한다."""
        inputs = {
            "Gender": "male",
            "Age": 30,
            "Height": 170.0,
            "Weight": 65.0,
            "Duration": float(duration),
            "Heart_Rate": float(heart_rate),
        }
        return app.predict_calories(self.model, inputs)

    def expected_row(self, name: str, duration: int, heart_rate: int) -> str:
        """표의 총 칼로리와 kcal/min을 실제 Pipeline 결과로 계산한다."""
        calories = self.predict(duration, heart_rate)
        return (
            f"{name} | {duration:.2f}분 | {heart_rate:.2f}bpm | "
            f"{calories:.2f} kcal | {calories / duration:.2f} kcal/min"
        )

    def run_cli(
        self,
        title: str,
        inputs: list[str],
        expected_output: list[str],
        expected_counts: dict[str, int] | None = None,
    ) -> str:
        """실제 앱 프로세스를 제한 시간 안에 실행하고 출력과 종료 코드를 확인한다."""
        user_input = "\n".join(inputs) + "\n"
        try:
            result = subprocess.run(
                [sys.executable, str(APP_PATH)],
                cwd=PROJECT_DIR,
                input=user_input,
                text=True,
                capture_output=True,
                timeout=TEST_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            partial_output = error.stdout or ""
            if isinstance(partial_output, bytes):
                partial_output = partial_output.decode("utf-8", errors="replace")
            self.records.extend([f"[TIMEOUT] {title}", partial_output, ""])
            self.fail(f"{title}: CLI가 {TEST_TIMEOUT_SECONDS}초 안에 끝나지 않았습니다.")

        try:
            self.assertEqual(result.returncode, 0, result.stderr)
            for expected in expected_output:
                self.assertIn(expected, result.stdout)
            for expected, count in (expected_counts or {}).items():
                self.assertEqual(result.stdout.count(expected), count, expected)
        except AssertionError:
            self.records.extend([f"[FAIL] {title}", result.stdout, ""])
            raise

        self.records.extend([f"[PASS] {title}", result.stdout, ""])
        return result.stdout

    def test_compare_two_conditions_and_calorie_formula(self) -> None:
        pairs = [(10, 90), (20, 100)]
        self.run_cli(
            "두 조건 비교 및 분당 칼로리 계산",
            feature3_input(pairs),
            [
                self.expected_row("A", *pairs[0]),
                self.expected_row("B", *pairs[1]),
                "분당 예상 칼로리(kcal/min) 최대-최소 차이: 1.45",
                "분당 칼로리가 높다고 해서 반드시 더 건강하거나 안전한 운동이라는 뜻은 아닙니다.",
            ],
        )

    def test_compare_three_conditions(self) -> None:
        pairs = [(10, 90), (20, 100), (25, 110)]
        self.run_cli(
            "세 조건 비교",
            feature3_input(pairs),
            [
                self.expected_row(chr(ord("A") + index), *pair)
                for index, pair in enumerate(pairs)
            ]
            + [
                "총 예상 칼로리(kcal) 최고: C (165.22)",
                "분당 예상 칼로리(kcal/min) 최고: C (6.61)",
            ],
        )

    def test_compare_five_conditions(self) -> None:
        pairs = [(10, 90), (20, 100), (25, 110), (15, 105), (30, 120)]
        self.run_cli(
            "다섯 조건 비교",
            feature3_input(pairs),
            [
                self.expected_row(chr(ord("A") + index), *pair)
                for index, pair in enumerate(pairs)
            ],
        )

    def test_equal_conditions_are_reported_as_ties(self) -> None:
        self.run_cli(
            "동일 조건 동률 처리",
            feature3_input([(10, 90), (10, 90)]),
            [
                "총 예상 칼로리(kcal) 최고: A, B (35.44)",
                "총 예상 칼로리(kcal) 최저: A, B (35.44)",
                "총 예상 칼로리(kcal) 최대-최소 차이: 0.00",
                "분당 예상 칼로리(kcal/min) 최고: A, B (3.54)",
                "분당 예상 칼로리(kcal/min) 최저: A, B (3.54)",
                "분당 예상 칼로리(kcal/min) 최대-최소 차이: 0.00",
            ],
        )

    def test_invalid_condition_count_retries(self) -> None:
        values = [
            "3", *COMMON_BODY, "0", "1", "6", "2.5", "nan", "inf", "abc", "2",
            "10", "90", "20", "100", "0",
        ]
        self.run_cli(
            "조건 개수의 범위·정수·숫자 검증",
            values,
            [
                "비교할 조건 개수는 2~5 사이로 입력해 주세요.",
                "비교할 조건 개수는 정수로 입력해 주세요.",
                "유한한 숫자로 입력해 주세요.",
                "숫자로 입력해 주세요.",
                "A | 10.00분",
            ],
            {
                "비교할 조건 개수는 2~5 사이로 입력해 주세요.": 3,
                "비교할 조건 개수는 정수로 입력해 주세요.": 1,
                "유한한 숫자로 입력해 주세요.": 2,
            },
        )

    def test_invalid_duration_retries(self) -> None:
        values = [
            "3", *COMMON_BODY, "2", "0", "31", "abc", "nan", "inf", "-inf",
            "10", "90", "20", "100", "0",
        ]
        self.run_cli(
            "운동 시간의 범위·숫자 검증",
            values,
            [
                "입력 범위를 벗어났습니다. 1~30분 사이로 입력해 주세요.",
                "숫자로 입력해 주세요.",
                "유한한 숫자로 입력해 주세요.",
                "A | 10.00분",
            ],
            {
                "입력 범위를 벗어났습니다. 1~30분 사이로 입력해 주세요.": 2,
                "유한한 숫자로 입력해 주세요.": 3,
            },
        )

    def test_invalid_heart_rate_retries(self) -> None:
        values = [
            "3", *COMMON_BODY, "2", "10", "66", "129", "abc", "nan", "inf",
            "-inf", "90", "20", "100", "0",
        ]
        self.run_cli(
            "평균 심박수의 범위·숫자 검증",
            values,
            [
                "입력 범위를 벗어났습니다. 67~128bpm 사이로 입력해 주세요.",
                "숫자로 입력해 주세요.",
                "유한한 숫자로 입력해 주세요.",
                "A | 10.00분",
            ],
            {
                "입력 범위를 벗어났습니다. 67~128bpm 사이로 입력해 주세요.": 2,
                "유한한 숫자로 입력해 주세요.": 3,
            },
        )

    def test_invalid_shared_body_inputs_retry(self) -> None:
        values = [
            "3", "alien", "male", "19", "30", "bad", "170", "35", "65",
            "2", "10", "90", "20", "100", "0",
        ]
        self.run_cli(
            "공통 신체 정보의 성별·나이·키·몸무게 검증",
            values,
            [
                "지원하지 않는 성별입니다.",
                "입력 범위를 벗어났습니다. 20~79세 사이로 입력해 주세요.",
                "숫자로 입력해 주세요.",
                "입력 범위를 벗어났습니다. 36~132kg 사이로 입력해 주세요.",
                "[공통 신체 정보]",
            ],
        )

    def test_total_calorie_leader_and_difference(self) -> None:
        pairs = [(30, 67), (10, 128), (20, 100)]
        self.run_cli(
            "총 칼로리 최고 조건과 최대-최소 차이",
            feature3_input(pairs),
            [
                self.expected_row(chr(ord("A") + index), *pair)
                for index, pair in enumerate(pairs)
            ]
            + [
                "총 예상 칼로리(kcal) 최고: A (116.61)",
                "총 예상 칼로리(kcal) 최저: B (63.36)",
                "총 예상 칼로리(kcal) 최대-최소 차이: 53.25",
            ],
        )

    def test_per_minute_leader_and_difference(self) -> None:
        pairs = [(30, 67), (10, 128), (20, 100)]
        self.run_cli(
            "분당 칼로리 최고 조건과 최대-최소 차이",
            feature3_input(pairs),
            [
                "분당 예상 칼로리(kcal/min) 최고: B (6.34)",
                "분당 예상 칼로리(kcal/min) 최저: A (3.89)",
                "분당 예상 칼로리(kcal/min) 최대-최소 차이: 2.45",
            ],
        )

    def test_feature_one_regression(self) -> None:
        self.run_cli(
            "기능 1 정상 예측 회귀 테스트",
            ["1", *COMMON_BODY, "20", "100", "0"],
            ["예상 칼로리 소모량: 99.71 kcal", "프로그램을 종료합니다."],
        )

    def test_feature_two_regression(self) -> None:
        self.run_cli(
            "기능 2 정상 탐색 회귀 테스트",
            ["2", *COMMON_BODY, "100", "80", "0"],
            [
                "선택된 운동 시간: 16분",
                "해당 시간의 예상 칼로리 소모량: 82.71 kcal",
                "프로그램을 종료합니다.",
            ],
        )

    def test_all_features_run_in_sequence(self) -> None:
        values = [
            "1", *COMMON_BODY, "20", "100",
            "2", *COMMON_BODY, "100", "80",
            "3", *COMMON_BODY, "2", "10", "90", "20", "100",
            "0",
        ]
        self.run_cli(
            "기능 1·2·3 연속 실행",
            values,
            [
                "예상 칼로리 소모량: 99.71 kcal",
                "선택된 운동 시간: 16분",
                "[운동 조건별 예측 비교]",
                "프로그램을 종료합니다.",
            ],
        )

    def test_menu_exits_normally(self) -> None:
        self.run_cli("메뉴 정상 종료", ["0"], ["프로그램을 종료합니다."])


if __name__ == "__main__":
    unittest.main(verbosity=2)
