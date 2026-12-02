"""실제 데이터를 정리하고 사용자 단위 학습/테스트 분할을 준비한다."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_utils import load_dataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RANDOM_STATE = 42


def make_preprocessor(features: pd.DataFrame, include_body_temp: bool = True) -> ColumnTransformer:
    """학습용 전처리기를 만든다. 실제 fit은 이후 학습 데이터에만 수행한다."""
    # 식별자와 선택적 체온 변수를 예측 변수에서 제외해 모델 비교가 가능하도록 한다.
    selected = features.drop(columns=["User_ID"], errors="ignore")
    if not include_body_temp:
        selected = selected.drop(columns=["Body_Temp"], errors="ignore")

    categorical_columns = selected.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()
    numeric_columns = selected.select_dtypes(include="number").columns.tolist()

    # 결측치 대체와 스케일링은 이 파이프라인이 fit될 때 학습 데이터만으로 추정된다.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def split_by_user(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """사용자 ID가 두 분할에 동시에 들어가지 않도록 행을 나눈다."""
    if "User_ID" not in data.columns:
        raise ValueError("사용자 단위 분할에 필요한 User_ID 열이 없습니다.")

    # ID가 없는 행은 서로 다른 가상 사용자가 아니라 각각 독립된 분할 그룹으로 취급한다.
    group_codes, known_users = pd.factorize(data["User_ID"], sort=False)
    missing_groups = group_codes == -1
    group_codes[missing_groups] = np.arange(
        len(known_users),
        len(known_users) + int(missing_groups.sum()),
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(data, groups=group_codes))
    return data.iloc[train_indices].copy(), data.iloc[test_indices].copy()


def make_group_labels(data: pd.DataFrame) -> pd.Series:
    """교차검증용 그룹 번호를 만든다. 같은 User_ID는 같은 그룹이 된다."""
    group_codes, known_users = pd.factorize(data["User_ID"], sort=False)
    missing_groups = group_codes == -1
    group_codes[missing_groups] = np.arange(
        len(known_users),
        len(known_users) + int(missing_groups.sum()),
    )
    return pd.Series(group_codes, name="group_id")


def run_preprocessing() -> dict[str, int]:
    """중복 행과 목표값 결측을 처리하고 원시 특징/목표 분할본을 저장한다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    original, _ = load_dataset(DATA_DIR)
    if "Calories" not in original.columns:
        raise ValueError("종속변수로 사용할 Calories 열을 찾을 수 없습니다.")
    if "User_ID" not in original.columns:
        raise ValueError("사용자 단위 분할에 필요한 User_ID 열을 찾을 수 없습니다.")

    original_rows = len(original)
    duplicate_rows = int(original.duplicated().sum())
    cleaned = original.drop_duplicates().copy()

    # 목표값을 알 수 없는 행은 지도학습에 사용할 수 없어 제외하고, 특징 결측은 학습용 파이프라인에서 처리한다.
    missing_target_rows = int(cleaned["Calories"].isna().sum())
    cleaned = cleaned.dropna(subset=["Calories"]).copy()
    if "Gender" in cleaned.columns:
        cleaned["Gender"] = cleaned["Gender"].astype("category")

    train, test = split_by_user(cleaned)
    train_ids = set(train["User_ID"].dropna().unique())
    test_ids = set(test["User_ID"].dropna().unique())
    shared_users = train_ids & test_ids
    if shared_users:
        raise RuntimeError(f"사용자 데이터 누수 방지 검증 실패: {len(shared_users)}명의 ID가 겹칩니다.")

    # 모델에 넣는 X에서는 User_ID와 Calories를 제외한다. 원시 분할본에는 원인 추적을 위해 ID를 보존한다.
    target_column = "Calories"
    feature_columns = [
        column for column in cleaned.columns if column not in {"User_ID", target_column}
    ]
    if "Body_Temp" in feature_columns:
        make_preprocessor(train[feature_columns], include_body_temp=True)
        make_preprocessor(train[feature_columns], include_body_temp=False)

    train[feature_columns].to_csv(RESULTS_DIR / "train_features.csv", index=False)
    test[feature_columns].to_csv(RESULTS_DIR / "test_features.csv", index=False)
    train[[target_column]].to_csv(RESULTS_DIR / "train_target.csv", index=False)
    test[[target_column]].to_csv(RESULTS_DIR / "test_target.csv", index=False)
    # 사용자 ID 원문은 모델 입력에 넣지 않고, CV 그룹 정보를 별도 숫자 파일로 제공한다.
    make_group_labels(train).to_frame().to_csv(
        RESULTS_DIR / "train_groups.csv",
        index=False,
    )

    result = {
        "original_rows": original_rows,
        "original_columns": len(original.columns),
        "duplicate_rows_removed": duplicate_rows,
        "missing_target_rows_removed": missing_target_rows,
        "cleaned_rows": len(cleaned),
        "feature_columns": len(feature_columns),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_users": len(train_ids),
        "test_users": len(test_ids),
        "train_groups": int(make_group_labels(train).nunique()),
    }

    report_lines = [
        "CalorieFit-AI 데이터 전처리 결과",
        "=" * 42,
        f"처리 전: {original_rows:,}행 × {len(original.columns):,}열",
        f"완전 중복 제거: {duplicate_rows:,}행",
        f"Calories 결측으로 제외: {missing_target_rows:,}행",
        f"처리 후: {len(cleaned):,}행 × {len(cleaned.columns):,}열",
        f"독립변수 수(User_ID 제외): {len(feature_columns):,}",
        f"학습 분할: {len(train):,}행, {len(train_ids):,}명의 사용자",
        f"테스트 분할: {len(test):,}행, {len(test_ids):,}명의 사용자",
        f"두 분할에 중복된 사용자 ID: {len(shared_users):,}",
        "분할 비율: GroupShuffleSplit(test_size=0.2), random_state=42",
        "Gender는 category로 표시했습니다.",
        "User_ID는 저장한 예측 변수 파일 및 모델 입력에서 제외했습니다.",
        "이상치는 행이나 값에서 제거하지 않았습니다.",
        "결측 특징값 대체와 스케일링/인코딩은 아직 적합하지 않았습니다.",
        "이후에는 make_preprocessor(X_train, ...)를 학습 데이터에만 fit하고, "
        "동일 변환기를 테스트 데이터에 transform해야 합니다.",
        "Body_Temp 포함/제외 모두에 사용할 수 있도록 원시 특징 열을 보존했습니다.",
        "train_groups.csv는 학습 데이터의 사용자 단위 교차검증에 사용합니다.",
        "저장 파일: train_features.csv, test_features.csv, train_target.csv, test_target.csv, train_groups.csv",
    ]
    (RESULTS_DIR / "preprocess_summary.txt").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    summary = run_preprocessing()
    for name, value in summary.items():
        print(f"{name}: {value:,}")
