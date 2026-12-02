"""저장된 모델 파이프라인으로 운동 칼로리를 예측하는 CLI 프로그램."""

import json
import math
import pickle
import zipfile
from pathlib import Path
from typing import Callable

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "calorie_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"
NUMERIC_FEATURES = ["Age", "Height", "Weight", "Duration", "Heart_Rate"]
EXPECTED_FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
]


class ResourceLoadError(RuntimeError):
    """모델 또는 메타데이터를 사용할 수 없을 때 발생하는 사용자 안내용 오류."""


def validate_metadata(metadata: object) -> dict:
    """메타데이터에 입력 변수, 성별 범주, 유효한 수치 범위가 있는지 확인한다."""
    if not isinstance(metadata, dict):
        raise ValueError("모델 메타데이터 형식이 올바르지 않습니다.")
    if metadata.get("input_features") != EXPECTED_FEATURES:
        raise ValueError("메타데이터의 모델 입력 변수 구성이 올바르지 않습니다.")

    categories = metadata.get("gender_categories")
    if not isinstance(categories, list) or not {"male", "female"}.issubset(categories):
        raise ValueError("메타데이터에 male과 female 성별 범주가 필요합니다.")

    ranges = metadata.get("numeric_input_ranges")
    if not isinstance(ranges, dict):
        raise ValueError("메타데이터에 수치 입력 범위가 없습니다.")
    for feature in NUMERIC_FEATURES:
        limits = ranges.get(feature)
        if not isinstance(limits, dict) or "min" not in limits or "max" not in limits:
            raise ValueError(f"{feature}의 입력 범위 정보가 없습니다.")
        try:
            minimum = float(limits["min"])
            maximum = float(limits["max"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{feature}의 입력 범위가 숫자가 아닙니다.") from error
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
            raise ValueError(f"{feature}의 입력 범위 설정이 올바르지 않습니다.")
    return metadata


def load_resources(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
):
    """저장된 전체 파이프라인과 입력 검증용 메타데이터를 읽는다."""
    if not model_path.is_file():
        raise FileNotFoundError("모델 파일을 찾을 수 없습니다. models/calorie_model.joblib을 확인하세요.")
    if not metadata_path.is_file():
        raise FileNotFoundError("모델 메타데이터를 찾을 수 없습니다. models/model_metadata.json을 확인하세요.")

    try:
        model = joblib.load(model_path)
    except (
        OSError,
        EOFError,
        ValueError,
        ImportError,
        pickle.UnpicklingError,
        AttributeError,
        KeyError,
        zipfile.BadZipFile,
    ) as error:
        raise ResourceLoadError(
            "모델을 불러오지 못했습니다. 파일 손상 여부와 joblib/scikit-learn 환경을 확인하세요."
        ) from error

    if not callable(getattr(model, "predict", None)):
        raise ResourceLoadError("저장된 모델에 예측 기능이 없어 사용할 수 없습니다.")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ResourceLoadError(
            "모델 메타데이터를 읽지 못했습니다. JSON 파일을 확인하세요."
        ) from error
    return model, validate_metadata(metadata)


def normalize_gender(value: str, categories: list[str]) -> str | None:
    """한국어·영어 성별 입력을 모델이 학습한 male/female 값으로 바꾼다."""
    normalized = value.strip().casefold()
    aliases = {
        "남성": "male",
        "남자": "male",
        "남": "male",
        "male": "male",
        "m": "male",
        "여성": "female",
        "여자": "female",
        "여": "female",
        "female": "female",
        "f": "female",
    }
    gender = aliases.get(normalized)
    if gender not in categories:
        return None
    return gender


def read_gender(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    categories: list[str],
) -> str:
    """올바른 남성 또는 여성 값이 들어올 때까지 다시 질문한다."""
    while True:
        value = input_fn("성별을 입력하세요 (남성/여성): ")
        gender = normalize_gender(value, categories)
        if gender is not None:
            return gender
        output_fn("지원하지 않는 성별입니다. 남성 또는 여성으로 입력해 주세요.")


def read_number(
    prompt: str,
    feature: str,
    bounds: dict,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    integer: bool = False,
) -> int | float:
    """숫자를 확인하고 메타데이터에 저장된 학습 범위 안의 값만 받는다."""
    minimum = float(bounds["min"])
    maximum = float(bounds["max"])
    while True:
        raw_value = input_fn(prompt).strip()
        try:
            value = float(raw_value)
        except ValueError:
            output_fn("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            output_fn("유한한 숫자로 입력해 주세요.")
            continue
        if integer and not value.is_integer():
            output_fn("나이는 정수로 입력해 주세요.")
            continue
        if not minimum <= value <= maximum:
            unit = {
                "Age": "세",
                "Height": "cm",
                "Weight": "kg",
                "Duration": "분",
                "Heart_Rate": "bpm",
            }[feature]
            output_fn(
                f"입력 범위를 벗어났습니다. {minimum:g}~{maximum:g}{unit} 사이로 입력해 주세요."
            )
            continue
        return int(value) if integer else value


def collect_user_inputs(
    metadata: dict,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, int | float | str]:
    """필요한 여섯 가지 모델 입력을 순서대로 받아 하나의 딕셔너리로 묶는다."""
    bounds = metadata["numeric_input_ranges"]
    return {
        "Gender": read_gender(input_fn, output_fn, metadata["gender_categories"]),
        "Age": read_number("나이(세): ", "Age", bounds["Age"], input_fn, output_fn, integer=True),
        "Height": read_number("키(cm): ", "Height", bounds["Height"], input_fn, output_fn),
        "Weight": read_number("몸무게(kg): ", "Weight", bounds["Weight"], input_fn, output_fn),
        "Duration": read_number("운동 시간(분): ", "Duration", bounds["Duration"], input_fn, output_fn),
        "Heart_Rate": read_number(
            "운동 중 평균 심박수(bpm): ",
            "Heart_Rate",
            bounds["Heart_Rate"],
            input_fn,
            output_fn,
        ),
    }


def predict_calories(model, user_inputs: dict[str, int | float | str]) -> float:
    """사용자 입력을 한 행의 DataFrame으로 만들어 저장된 Pipeline으로 예측한다."""
    features = pd.DataFrame(
        [{feature: user_inputs[feature] for feature in EXPECTED_FEATURES}],
        columns=EXPECTED_FEATURES,
    )
    features["Gender"] = features["Gender"].astype("category")
    prediction = model.predict(features)
    return float(prediction[0])


def predict_calories_for_durations(
    model,
    fixed_inputs: dict[str, int | float | str],
    durations: list[int],
) -> list[float]:
    """고정한 사용자 정보에 여러 운동 시간을 적용해 한 번에 예측한다."""
    rows = [
        {**fixed_inputs, "Duration": duration}
        for duration in durations
    ]
    features = pd.DataFrame(rows, columns=EXPECTED_FEATURES)
    features["Gender"] = features["Gender"].astype("category")
    return [float(value) for value in model.predict(features)]


def display_prediction(
    model,
    metadata: dict,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """사용자 입력, 총 칼로리, 분당 칼로리를 안내한다."""
    user_inputs = collect_user_inputs(metadata, input_fn, output_fn)
    try:
        calories = predict_calories(model, user_inputs)
    except (ValueError, TypeError, RuntimeError) as error:
        output_fn(f"예측 중 오류가 발생했습니다: {type(error).__name__}. 입력값과 모델을 확인해 주세요.")
        return

    duration = float(user_inputs["Duration"])
    gender_label = "남성" if user_inputs["Gender"] == "male" else "여성"
    output_fn("\n[입력 정보]")
    output_fn(f"성별: {gender_label}")
    output_fn(f"나이: {user_inputs['Age']}세")
    output_fn(f"키: {float(user_inputs['Height']):.2f}cm")
    output_fn(f"몸무게: {float(user_inputs['Weight']):.2f}kg")
    output_fn(f"운동 시간: {duration:.2f}분")
    output_fn(f"평균 심박수: {float(user_inputs['Heart_Rate']):.2f}bpm")
    output_fn(f"\n예상 칼로리 소모량: {calories:.2f} kcal")
    output_fn(f"분당 예상 칼로리 소모량: {calories / duration:.2f} kcal/min")
    output_fn(
        "안내: 각 입력이 학습 범위 안이어도 변수 조합에 따라 예측 신뢰성이 낮을 수 있습니다."
    )
    output_fn("예측값은 참고용이며 실제 측정값이나 의학적 운동 처방이 아닙니다.\n")


def read_positive_finite_number(
    prompt: str,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> float:
    """목표 칼로리로 사용할 유한한 양수를 받을 때까지 다시 질문한다."""
    while True:
        raw_value = input_fn(prompt).strip()
        try:
            value = float(raw_value)
        except ValueError:
            output_fn("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            output_fn("목표 칼로리는 유한한 숫자로 입력해 주세요.")
            continue
        if value <= 0:
            output_fn("목표 칼로리는 0보다 큰 양수로 입력해 주세요.")
            continue
        return value


def collect_duration_search_inputs(
    metadata: dict,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> tuple[dict[str, int | float | str], float]:
    """목표 시간 탐색에 필요한 신체 정보와 평균 심박수, 목표 칼로리를 받는다."""
    bounds = metadata["numeric_input_ranges"]
    fixed_inputs: dict[str, int | float | str] = {
        "Gender": read_gender(input_fn, output_fn, metadata["gender_categories"]),
        "Age": read_number("나이(세): ", "Age", bounds["Age"], input_fn, output_fn, integer=True),
        "Height": read_number("키(cm): ", "Height", bounds["Height"], input_fn, output_fn),
        "Weight": read_number("몸무게(kg): ", "Weight", bounds["Weight"], input_fn, output_fn),
        "Heart_Rate": read_number(
            "가정한 운동 중 평균 심박수(bpm): ",
            "Heart_Rate",
            bounds["Heart_Rate"],
            input_fn,
            output_fn,
        ),
    }
    target_calories = read_positive_finite_number(
        "목표 칼로리 소모량(kcal): ",
        input_fn,
        output_fn,
    )
    return fixed_inputs, target_calories


def display_duration_search(
    model,
    metadata: dict,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """전체 허용 운동 시간을 탐색해 목표를 충족하는 최단 시간을 안내한다."""
    fixed_inputs, target_calories = collect_duration_search_inputs(
        metadata, input_fn, output_fn
    )
    duration_bounds = metadata["numeric_input_ranges"]["Duration"]
    first_duration = math.ceil(float(duration_bounds["min"]))
    last_duration = math.floor(float(duration_bounds["max"]))
    if first_duration > last_duration:
        output_fn("운동 시간 범위에 탐색 가능한 1분 간격 후보가 없습니다.")
        return

    durations = list(range(first_duration, last_duration + 1))
    try:
        predictions = predict_calories_for_durations(model, fixed_inputs, durations)
    except (ValueError, TypeError, RuntimeError) as error:
        output_fn(
            f"예측 중 오류가 발생했습니다: {type(error).__name__}. 입력값과 모델을 확인해 주세요."
        )
        return

    candidates = list(zip(durations, predictions))
    selected = next(
        (candidate for candidate in candidates if candidate[1] >= target_calories),
        None,
    )
    if selected is None:
        selected = max(candidates, key=lambda candidate: candidate[1])
        output_fn("\n학습 데이터 범위 안에서는 목표 칼로리를 달성할 수 없습니다.")
        output_fn(
            f"가장 높은 예상 소모량: {selected[1]:.2f} kcal "
            f"({selected[0]}분)"
        )
    else:
        output_fn("\n목표를 달성하는 예상 최소 운동 시간:")

    duration, predicted_calories = selected
    gender_label = "남성" if fixed_inputs["Gender"] == "male" else "여성"
    output_fn("\n[입력 및 탐색 결과]")
    output_fn(f"성별: {gender_label}")
    output_fn(f"나이: {fixed_inputs['Age']}세")
    output_fn(f"키: {float(fixed_inputs['Height']):.2f}cm")
    output_fn(f"몸무게: {float(fixed_inputs['Weight']):.2f}kg")
    output_fn(f"가정한 평균 심박수: {float(fixed_inputs['Heart_Rate']):.2f}bpm")
    output_fn(f"목표 칼로리 소모량: {target_calories:.2f} kcal")
    output_fn(f"선택된 운동 시간: {duration}분")
    output_fn(f"해당 시간의 예상 칼로리 소모량: {predicted_calories:.2f} kcal")
    output_fn(
        f"목표 대비 예측 칼로리 차이: {predicted_calories - target_calories:+.2f} kcal"
    )
    output_fn(f"분당 예상 칼로리 소모량: {predicted_calories / duration:.2f} kcal/min")
    output_fn(f"탐색한 운동 시간 범위: {first_duration}~{last_duration}분 (1분 간격)")
    output_fn("안내: 운동 중 평균 심박수가 일정하다고 가정한 예측입니다.")
    output_fn(
        "각 입력이 학습 범위 안이어도 실제 데이터에서 드문 변수 조합은 예측 신뢰성이 낮을 수 있습니다."
    )
    output_fn("결과는 참고용 시뮬레이션이며 실제 운동 처방이나 건강상 권고가 아닙니다.\n")


def read_comparison_count(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> int:
    """2~5 범위의 정수 조건 개수를 받을 때까지 다시 질문한다."""
    while True:
        raw_value = input_fn("비교할 운동 조건 개수(2~5): ").strip()
        try:
            value = float(raw_value)
        except ValueError:
            output_fn("숫자로 입력해 주세요.")
            continue

        if not math.isfinite(value):
            output_fn("유한한 숫자로 입력해 주세요.")
            continue
        if not value.is_integer():
            output_fn("비교할 조건 개수는 정수로 입력해 주세요.")
            continue
        if not 2 <= value <= 5:
            output_fn("비교할 조건 개수는 2~5 사이로 입력해 주세요.")
            continue
        return int(value)


def collect_comparison_conditions(
    metadata: dict,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> tuple[dict[str, int | float | str], list[dict[str, int | float | str]]]:
    """공통 신체 정보를 한 번 받고 각 운동 조건의 시간과 심박수를 모은다."""
    bounds = metadata["numeric_input_ranges"]
    body_inputs: dict[str, int | float | str] = {
        "Gender": read_gender(input_fn, output_fn, metadata["gender_categories"]),
        "Age": read_number("나이(세): ", "Age", bounds["Age"], input_fn, output_fn, integer=True),
        "Height": read_number("키(cm): ", "Height", bounds["Height"], input_fn, output_fn),
        "Weight": read_number("몸무게(kg): ", "Weight", bounds["Weight"], input_fn, output_fn),
    }
    count = read_comparison_count(input_fn, output_fn)
    conditions: list[dict[str, int | float | str]] = []

    for index in range(count):
        name = chr(ord("A") + index)
        output_fn(f"\n[{name} 조건 입력]")
        conditions.append(
            {
                "Name": name,
                "Duration": read_number(
                    f"{name} 조건 운동 시간(분): ",
                    "Duration",
                    bounds["Duration"],
                    input_fn,
                    output_fn,
                ),
                "Heart_Rate": read_number(
                    f"{name} 조건 평균 심박수(bpm): ",
                    "Heart_Rate",
                    bounds["Heart_Rate"],
                    input_fn,
                    output_fn,
                ),
            }
        )
    return body_inputs, conditions


def round_for_display(value: float) -> float:
    """화면에 표시하는 둘째 자리 값과 동률 판정 값을 일치시킨다."""
    return float(f"{value:.2f}")


def display_extreme_conditions(
    label: str,
    values: dict[str, float],
    output_fn: Callable[[str], None],
) -> None:
    """표시 자릿수 기준으로 최댓값·최솟값 조건과 차이를 안내한다."""
    maximum = max(values.values())
    minimum = min(values.values())
    maximum_names = [name for name, value in values.items() if value == maximum]
    minimum_names = [name for name, value in values.items() if value == minimum]
    output_fn(f"{label} 최고: {', '.join(maximum_names)} ({maximum:.2f})")
    output_fn(f"{label} 최저: {', '.join(minimum_names)} ({minimum:.2f})")
    output_fn(f"{label} 최대-최소 차이: {maximum - minimum:.2f}")


def display_efficiency_comparison(
    model,
    metadata: dict,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """2~5개 운동 조건의 예측 칼로리와 분당 효율을 표로 비교한다."""
    body_inputs, conditions = collect_comparison_conditions(
        metadata, input_fn, output_fn
    )
    results: list[dict[str, str | float]] = []

    try:
        for condition in conditions:
            model_inputs = {
                **body_inputs,
                "Duration": condition["Duration"],
                "Heart_Rate": condition["Heart_Rate"],
            }
            calories = predict_calories(model, model_inputs)
            if not math.isfinite(calories):
                raise ValueError("모델이 유한하지 않은 칼로리 값을 반환했습니다.")
            duration = float(condition["Duration"])
            results.append(
                {
                    "Name": str(condition["Name"]),
                    "Duration": duration,
                    "Heart_Rate": float(condition["Heart_Rate"]),
                    "Calories": calories,
                    "Per_Minute": calories / duration,
                }
            )
    except (ValueError, TypeError, RuntimeError) as error:
        output_fn(
            f"비교 결과를 계산하지 못했습니다: {type(error).__name__}. 입력값과 모델을 확인해 주세요."
        )
        return

    output_fn("\n[공통 신체 정보]")
    output_fn(f"성별: {'남성' if body_inputs['Gender'] == 'male' else '여성'}")
    output_fn(f"나이: {body_inputs['Age']}세")
    output_fn(f"키: {float(body_inputs['Height']):.2f}cm")
    output_fn(f"몸무게: {float(body_inputs['Weight']):.2f}kg")
    output_fn("\n[운동 조건별 예측 비교]")
    output_fn("조건 | 운동 시간 | 평균 심박수 | 예상 칼로리 | 분당 칼로리")
    output_fn("-" * 67)
    for result in results:
        output_fn(
            f"{result['Name']} | {result['Duration']:.2f}분 | "
            f"{result['Heart_Rate']:.2f}bpm | "
            f"{result['Calories']:.2f} kcal | "
            f"{result['Per_Minute']:.2f} kcal/min"
        )

    calories_by_condition = {
        str(result["Name"]): round_for_display(float(result["Calories"]))
        for result in results
    }
    per_minute_by_condition = {
        str(result["Name"]): round_for_display(float(result["Per_Minute"]))
        for result in results
    }
    output_fn("\n[조건별 최대·최소 비교]")
    output_fn("순위와 동률은 표에 표시된 소수점 둘째 자리 값 기준입니다.")
    display_extreme_conditions("총 예상 칼로리(kcal)", calories_by_condition, output_fn)
    display_extreme_conditions(
        "분당 예상 칼로리(kcal/min)",
        per_minute_by_condition,
        output_fn,
    )
    output_fn(
        "안내: 분당 칼로리가 높다고 해서 반드시 더 건강하거나 안전한 운동이라는 뜻은 아닙니다."
    )
    output_fn(
        "각 입력이 학습 범위 안이어도 실제 데이터에서 드문 변수 조합은 예측 신뢰성이 낮을 수 있습니다."
    )
    output_fn("예측값은 참고용이며 의학적 운동 처방이나 건강상 권고가 아닙니다.\n")


def print_menu(output_fn: Callable[[str], None] = print) -> None:
    """메뉴를 한곳에서 출력해 향후 기능을 추가하기 쉽게 한다."""
    output_fn("\n===== CalorieFit-AI =====")
    output_fn("1. 예상 칼로리 소모량 계산")
    output_fn("2. 목표 운동 시간 탐색")
    output_fn("3. 운동 조건별 효율 비교")
    output_fn("4. 프로그램 종료 (0도 종료 가능)")


def run_menu(
    model,
    metadata: dict,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """메뉴를 반복 표시하고 구현된 기능과 개발 예정 안내를 연결한다."""
    while True:
        print_menu(output_fn)
        choice = input_fn("메뉴 번호를 입력하세요: ").strip()
        if choice in {"0", "4"}:
            output_fn("프로그램을 종료합니다.")
            return
        if choice == "1":
            display_prediction(model, metadata, input_fn, output_fn)
        elif choice == "2":
            display_duration_search(model, metadata, input_fn, output_fn)
        elif choice == "3":
            display_efficiency_comparison(model, metadata, input_fn, output_fn)
        else:
            output_fn("존재하지 않는 메뉴 번호입니다. 1, 2, 3, 4 또는 0을 입력해 주세요.")


def main(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """프로그램 시작 시 리소스를 확인하고, 오류도 한국어로 안내한다."""
    try:
        model, metadata = load_resources(model_path, metadata_path)
    except FileNotFoundError as error:
        output_fn(f"시작할 수 없습니다: {error}")
        return 1
    except (ResourceLoadError, ValueError) as error:
        output_fn(f"시작할 수 없습니다: {error}")
        return 1

    try:
        run_menu(model, metadata, input_fn, output_fn)
    except EOFError:
        output_fn("\n입력이 종료되어 프로그램을 마칩니다.")
    except KeyboardInterrupt:
        output_fn("\n사용자 요청으로 프로그램을 마칩니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
