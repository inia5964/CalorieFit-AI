"""Random Forest를 교차검증으로 튜닝하고 최종 모델을 평가·저장한다."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from preprocess import RANDOM_STATE, make_preprocessor
from train import load_training_data


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "calorie_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
TARGET_NAME = "Calories"
FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
]
N_ITER = 12
SCORING = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
}
PARAMETER_DISTRIBUTIONS = {
    "regressor__n_estimators": [100, 150, 200, 250],
    "regressor__max_depth": [None, 10, 15, 20, 30],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": [0.6, 0.8, 1.0, "sqrt"],
}


def build_random_forest_pipeline(features: pd.DataFrame) -> Pipeline:
    """기존 ColumnTransformer를 포함한 체온 제외 Random Forest 파이프라인."""
    selected_features = features[FEATURES].copy()
    preprocessor = make_preprocessor(selected_features, include_body_temp=False)
    estimator = RandomForestRegressor(
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", estimator),
        ]
    )


def get_cv_splits(features: pd.DataFrame, target: pd.Series, groups: np.ndarray):
    """반복 사용자 여부에 따라 사용자 단위 또는 일반 5-fold 분할을 준비한다."""
    if pd.Series(groups).duplicated().any():
        splitter = GroupKFold(n_splits=5)
        return list(splitter.split(features, target, groups=groups)), "GroupKFold"
    splitter = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(features, target)), "KFold"


def summarize_cross_validation(scores: dict[str, np.ndarray]) -> dict[str, float]:
    """교차검증 fold 점수를 평균과 표준편차로 요약한다."""
    summary = {}
    for metric in SCORING:
        values = np.asarray(scores[f"test_{metric}"], dtype=float)
        if metric != "r2":
            values = -values
        summary[f"{metric}_mean"] = float(values.mean())
        summary[f"{metric}_std"] = float(values.std(ddof=1))
    return summary


def baseline_cv_metrics(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """기본 Random Forest를 튜닝 모델과 동일한 fold·지표로 평가한다."""
    scores = cross_validate(
        pipeline,
        features,
        target,
        scoring=SCORING,
        cv=cv_splits,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    return summarize_cross_validation(scores)


def verify_previous_baseline(current: dict[str, float]) -> dict[str, float]:
    """이번 기본 모델 CV가 이전 단계의 보고 결과와 일치하는지 확인한다."""
    result_path = RESULTS_DIR / "model_comparison.csv"
    if not result_path.is_file():
        raise FileNotFoundError(f"이전 모델 비교 결과가 없습니다: {result_path}")

    previous = pd.read_csv(result_path)
    match = previous[
        (previous["model"] == "Random Forest")
        & (previous["feature_set"] == "Body_Temp excluded")
    ]
    if len(match) != 1:
        raise ValueError("이전 비교표에서 체온 제외 Random Forest 결과를 하나 찾지 못했습니다.")

    previous_row = match.iloc[0]
    verified = {}
    for metric in ("r2", "mae", "mse", "rmse"):
        expected = float(previous_row[f"{metric}_mean"])
        actual = current[f"{metric}_mean"]
        if not np.isclose(actual, expected, rtol=0, atol=1e-6):
            raise RuntimeError(
                f"기본 모델 {metric.upper()}가 이전 결과와 다릅니다: "
                f"이전={expected:.8f}, 현재={actual:.8f}"
            )
        verified[metric] = expected
    return verified


def export_search_results(search: RandomizedSearchCV) -> pd.DataFrame:
    """탐색한 각 파라미터 조합과 교차검증 평균·표준편차를 CSV로 저장한다."""
    cv_results = pd.DataFrame(search.cv_results_)
    output = pd.DataFrame(
        {
            "rank_by_r2": cv_results["rank_test_r2"],
            "r2_mean": cv_results["mean_test_r2"],
            "r2_std": cv_results["std_test_r2"],
            "mae_mean": -cv_results["mean_test_mae"],
            "mae_std": cv_results["std_test_mae"],
            "mse_mean": -cv_results["mean_test_mse"],
            "mse_std": cv_results["std_test_mse"],
            "rmse_mean": -cv_results["mean_test_rmse"],
            "rmse_std": cv_results["std_test_rmse"],
        }
    )
    params = pd.json_normalize(cv_results["params"]).rename(
        columns={
            "regressor__n_estimators": "n_estimators",
            "regressor__max_depth": "max_depth",
            "regressor__min_samples_split": "min_samples_split",
            "regressor__min_samples_leaf": "min_samples_leaf",
            "regressor__max_features": "max_features",
        }
    )
    output = pd.concat([output, params], axis=1).sort_values(
        ["rank_by_r2", "rmse_mean"]
    )
    output.to_csv(RESULTS_DIR / "tuning_results.csv", index=False, float_format="%.8f")
    return output


def summarize_search_best(search: RandomizedSearchCV) -> dict[str, float]:
    """RandomizedSearchCV가 고른 파라미터의 5개 fold 결과를 표준 형식으로 반환한다."""
    index = int(search.best_index_)
    result = {}
    for metric in SCORING:
        mean = float(search.cv_results_[f"mean_test_{metric}"][index])
        std = float(search.cv_results_[f"std_test_{metric}"][index])
        if metric != "r2":
            mean = -mean
        result[f"{metric}_mean"] = mean
        result[f"{metric}_std"] = std
    return result


def save_comparison_plot(
    baseline: dict[str, float],
    tuned: dict[str, float],
    selected_name: str,
) -> str:
    """기본·튜닝 모델의 교차검증 평균과 fold 간 표준편차를 비교한다."""
    labels = ["Default Random Forest", "Tuned Random Forest"]
    colors = ["#4C78A8", "#F58518"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for axis, metric, title, ylabel in zip(
        axes,
        ["r2", "mae", "rmse"],
        ["R-squared", "MAE", "RMSE"],
        ["R-squared", "MAE (calories)", "RMSE (calories)"],
        strict=True,
    ):
        values = [baseline[f"{metric}_mean"], tuned[f"{metric}_mean"]]
        errors = [baseline[f"{metric}_std"], tuned[f"{metric}_std"]]
        axis.bar(labels, values, yerr=errors, capsize=4, color=colors)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=15)
    fig.suptitle(f"Default vs Tuned Random Forest (Selected: {selected_name})")
    fig.tight_layout()
    filename = "tuning_cv_comparison.png"
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)
    return filename


def save_test_plots(
    actual: pd.Series,
    predicted: np.ndarray,
    pipeline: Pipeline,
) -> tuple[list[str], pd.DataFrame]:
    """테스트 결과 산점도·잔차 분포와 실제 파이프라인의 변수 중요도를 저장한다."""
    plot_files = []
    residuals = actual.to_numpy(dtype=float) - predicted

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predicted, alpha=0.55, s=22, color="#4C78A8")
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    axis.plot([lower, upper], [lower, upper], color="#E45756", linestyle="--", label="Ideal prediction")
    axis.set(
        title="Actual vs Predicted Calories (Test Set)",
        xlabel="Actual Calories",
        ylabel="Predicted Calories",
    )
    axis.legend()
    fig.tight_layout()
    filename = "test_actual_vs_predicted.png"
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)
    plot_files.append(filename)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(residuals, bins=35, color="#72B7B2", edgecolor="white")
    axis.axvline(0, color="#E45756", linestyle="--", label="Zero error")
    axis.set(
        title="Prediction Residual Distribution (Test Set)",
        xlabel="Residual (Actual - Predicted Calories)",
        ylabel="Frequency",
    )
    axis.legend()
    fig.tight_layout()
    filename = "test_residual_distribution.png"
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)
    plot_files.append(filename)

    # 전처리기의 실제 출력 이름을 사용해 원-핫 인코딩된 변수까지 정확히 표시한다.
    preprocessor = pipeline.named_steps["preprocessor"]
    forest = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = forest.feature_importances_
    if len(feature_names) != len(importances):
        raise RuntimeError("전처리 특징명과 Random Forest 중요도 길이가 일치하지 않습니다.")
    importance_table = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)
    importance_table.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False,
        float_format="%.8f",
    )

    fig, axis = plt.subplots(figsize=(9, 6))
    ordered = importance_table.sort_values("importance", ascending=True)
    axis.barh(ordered["feature"], ordered["importance"], color="#F58518")
    axis.set(
        title="Random Forest Feature Importance",
        xlabel="Impurity-based Importance",
        ylabel="Transformed Feature",
    )
    fig.tight_layout()
    filename = "random_forest_feature_importance.png"
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)
    plot_files.append(filename)
    return plot_files, importance_table


def get_input_ranges(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    """학습 데이터에서 앱 입력 검증에 사용할 수치 범위와 Gender 범주를 구한다."""
    ranges = {}
    for feature in FEATURES:
        if feature == "Gender":
            continue
        values = pd.to_numeric(features[feature], errors="raise")
        ranges[feature] = {
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return ranges


def write_evaluation_report(
    baseline_metrics: dict[str, float],
    tuned_metrics: dict[str, float],
    selected_metrics: dict[str, float],
    selected_name: str,
    best_params: dict[str, object],
    test_metrics: dict[str, float],
    train_features: pd.DataFrame,
    test_rows: int,
    cv_name: str,
    importance_table: pd.DataFrame,
    plot_files: list[str],
    model_size: int,
    predictions_match: bool,
) -> str:
    """튜닝·최종 평가·저장 검증의 실제 결과를 보고서에 기록한다."""
    ranges = get_input_ranges(train_features)
    lines = [
        "CalorieFit-AI 최종 Random Forest 튜닝 및 평가",
        "=" * 54,
        "기존 결과 확인:",
        "- 기본 Random Forest / 체온 제외 CV 지표가 model_comparison.csv와 허용 오차 1e-6 이내로 일치했습니다.",
        f"- 기본 CV: R² {baseline_metrics['r2_mean']:.8f} ± {baseline_metrics['r2_std']:.8f}; "
        f"MAE {baseline_metrics['mae_mean']:.6f}; MSE {baseline_metrics['mse_mean']:.6f}; "
        f"RMSE {baseline_metrics['rmse_mean']:.6f}",
        "",
        "[탐색한 하이퍼파라미터]",
        f"- n_estimators: {PARAMETER_DISTRIBUTIONS['regressor__n_estimators']}",
        f"- max_depth: {PARAMETER_DISTRIBUTIONS['regressor__max_depth']}",
        f"- min_samples_split: {PARAMETER_DISTRIBUTIONS['regressor__min_samples_split']}",
        f"- min_samples_leaf: {PARAMETER_DISTRIBUTIONS['regressor__min_samples_leaf']}",
        f"- max_features: {PARAMETER_DISTRIBUTIONS['regressor__max_features']}",
        f"- RandomizedSearchCV: {N_ITER}개 조합, 5-fold, {cv_name}, random_state={RANDOM_STATE}",
        "",
        "[최적 하이퍼파라미터]",
        *[f"- {name}: {value}" for name, value in best_params.items()],
        "",
        "[기본 모델과 튜닝 모델의 CV 비교: 평균 ± 표준편차]",
        f"- 기본: R² {baseline_metrics['r2_mean']:.8f} ± {baseline_metrics['r2_std']:.8f}; "
        f"MAE {baseline_metrics['mae_mean']:.6f} ± {baseline_metrics['mae_std']:.6f}; "
        f"MSE {baseline_metrics['mse_mean']:.6f} ± {baseline_metrics['mse_std']:.6f}; "
        f"RMSE {baseline_metrics['rmse_mean']:.6f} ± {baseline_metrics['rmse_std']:.6f}",
        f"- 튜닝: R² {tuned_metrics['r2_mean']:.8f} ± {tuned_metrics['r2_std']:.8f}; "
        f"MAE {tuned_metrics['mae_mean']:.6f} ± {tuned_metrics['mae_std']:.6f}; "
        f"MSE {tuned_metrics['mse_mean']:.6f} ± {tuned_metrics['mse_std']:.6f}; "
        f"RMSE {tuned_metrics['rmse_mean']:.6f} ± {tuned_metrics['rmse_std']:.6f}",
        f"최종 선택: {selected_name}. 교차검증 평균 R²가 더 높은 모델을 우선하고, 동률일 때 RMSE가 낮은 모델을 선택했습니다.",
        f"- 선택 모델 CV: R² {selected_metrics['r2_mean']:.8f}, MAE {selected_metrics['mae_mean']:.6f}, "
        f"MSE {selected_metrics['mse_mean']:.6f}, RMSE {selected_metrics['rmse_mean']:.6f}",
        "튜닝 모델의 CV R²가 기본 모델보다 낮으면 기본 모델을 유지했습니다.",
        "",
        "[최종 독립 테스트 평가]",
        f"- 테스트 데이터: {test_rows:,}행",
        f"- 모델 입력: {', '.join(FEATURES)}",
        f"- 제외 변수: User_ID, Body_Temp",
        f"- R²: {test_metrics['r2']:.8f}",
        f"- MAE: {test_metrics['mae']:.6f}",
        f"- MSE: {test_metrics['mse']:.6f}",
        f"- RMSE: {test_metrics['rmse']:.6f}",
        f"- 프로젝트 테스트 R² 목표 0.8 이상: {'달성' if test_metrics['r2'] >= 0.8 else '미달성'}",
        "R²는 결정계수이며 분류 정확도가 아닙니다. 테스트 결과를 보고 재튜닝하지 않았습니다.",
        "",
        "[변수 중요도: 변환된 특징 이름 기준]",
        "중요도는 Random Forest의 분할 개선량에 기반하며 인과관계를 의미하지 않습니다.",
    ]
    lines.extend(
        f"- {row.feature}: {row.importance:.8f}"
        for row in importance_table.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "[학습 데이터 입력 범위]",
            *[
                f"- {feature}: {bounds['min']:g} ~ {bounds['max']:g}"
                for feature, bounds in ranges.items()
            ],
            f"- Gender 허용 범주: {', '.join(sorted(map(str, train_features['Gender'].unique())))}",
            "",
            "[모델 저장 및 재로딩 검증]",
            f"- 저장 위치: models/calorie_model.joblib ({model_size:,} bytes)",
            "- 저장 파일을 joblib.load()로 다시 불러왔습니다.",
            f"- 테스트 첫 20개 입력의 저장 전·후 예측 비교(atol=rtol=1e-12): {'통과' if predictions_match else '실패'}",
            "",
            "[한계]",
            "이 평가는 동일 공개 데이터셋의 고정 테스트 분할 기준이며, 다른 모집단에서의 일반화 성능을 보장하지 않습니다.",
            "데이터에 운동 종류·강도, 측정 장비 및 표본 모집 방법 정보가 없습니다.",
            "변수 중요도는 모델 내부의 예측 기여도이며 변수와 칼로리 사이의 인과효과가 아닙니다.",
            "Gender 범주나 수치 입력이 학습 범위를 벗어날 때의 사용자 경고는 다음 응용 프로그램 단계에서 구현해야 합니다.",
            "",
            "[생성한 그래프 및 결과]",
            "- results/tuning_results.csv",
            "- results/feature_importance.csv",
            *[f"- results/{filename}" for filename in plot_files],
            "- models/model_metadata.json",
            "- models/calorie_model.joblib",
        ]
    )
    report = "\n".join(lines) + "\n"
    (RESULTS_DIR / "final_model_evaluation.txt").write_text(report, encoding="utf-8")
    return report


def run_tuning_and_evaluation() -> str:
    """학습 데이터로 튜닝·모델 선정을 마친 뒤 테스트를 한 번 평가한다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 이 로더는 학습 자료와 테스트 행 개수만 읽으며 테스트 특성값은 아직 불러오지 않는다.
    train_features, train_target, groups, test_rows = load_training_data()
    train_features = train_features[FEATURES].copy()
    train_features["Gender"] = train_features["Gender"].astype("category")
    cv_splits, cv_name = get_cv_splits(train_features, train_target, groups)

    # 이전 단계 최고 조합과 같은 기본 설정을 같은 fold에 적용해 재현 여부부터 검증한다.
    baseline_pipeline = build_random_forest_pipeline(train_features)
    baseline_metrics = baseline_cv_metrics(
        baseline_pipeline,
        train_features,
        train_target,
        cv_splits,
    )
    verified_previous = verify_previous_baseline(baseline_metrics)
    print(
        "기존 CV 결과 확인 완료: "
        f"R2={verified_previous['r2']:.8f}, MAE={verified_previous['mae']:.6f}, "
        f"MSE={verified_previous['mse']:.6f}, RMSE={verified_previous['rmse']:.6f}"
    )

    # search pipeline도 전처리부터 모델까지 하나로 묶어 각 fold에서 전처리를 새로 적합한다.
    search = RandomizedSearchCV(
        estimator=build_random_forest_pipeline(train_features),
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=N_ITER,
        scoring=SCORING,
        refit="r2",
        cv=cv_splits,
        random_state=RANDOM_STATE,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
        verbose=1,
    )
    search.fit(train_features, train_target)
    tuning_results = export_search_results(search)
    tuned_metrics = summarize_search_best(search)
    best_params = {
        key.removeprefix("regressor__"): value
        for key, value in search.best_params_.items()
    }

    # R²를 주 기준으로 선택하고, 같은 R²라면 RMSE가 낮은 쪽을 우선한다.
    tuned_is_better = tuned_metrics["r2_mean"] > baseline_metrics["r2_mean"] or (
        np.isclose(tuned_metrics["r2_mean"], baseline_metrics["r2_mean"], atol=1e-12)
        and tuned_metrics["rmse_mean"] < baseline_metrics["rmse_mean"]
    )
    if tuned_is_better:
        final_pipeline = search.best_estimator_
        selected_name = "Tuned Random Forest"
        selected_metrics = tuned_metrics
    else:
        final_pipeline = baseline_pipeline.fit(train_features, train_target)
        selected_name = "Default Random Forest"
        selected_metrics = baseline_metrics
    print(
        f"선택 모델: {selected_name}; "
        f"기본 CV R2={baseline_metrics['r2_mean']:.8f}, "
        f"튜닝 CV R2={tuned_metrics['r2_mean']:.8f}"
    )

    # 모델 결정이 끝난 다음에만 테스트 특성 및 정답을 읽어 최종 평가한다.
    test_features = pd.read_csv(RESULTS_DIR / "test_features.csv")[FEATURES]
    test_target = pd.read_csv(RESULTS_DIR / "test_target.csv")[TARGET_NAME]
    test_features["Gender"] = test_features["Gender"].astype("category")
    if len(test_features) != test_rows or len(test_target) != test_rows:
        raise ValueError("테스트 변수/목표 데이터 행 수가 사전 확인한 분할 크기와 다릅니다.")
    predictions = final_pipeline.predict(test_features)
    test_mse = mean_squared_error(test_target, predictions)
    test_metrics = {
        "r2": float(r2_score(test_target, predictions)),
        "mae": float(mean_absolute_error(test_target, predictions)),
        "mse": float(test_mse),
        "rmse": float(np.sqrt(test_mse)),
    }

    # 학습된 전처리기와 회귀기를 함께 저장해 추론 시 별도 fit이 필요 없도록 한다.
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    reloaded_pipeline = joblib.load(MODEL_PATH)
    before_reload = final_pipeline.predict(test_features.iloc[:20])
    after_reload = reloaded_pipeline.predict(test_features.iloc[:20])
    # 저장 전후의 부동소수점 연산 순서 차이를 고려해 극소 허용오차로 검증한다.
    predictions_match = bool(
        np.allclose(before_reload, after_reload, rtol=1e-12, atol=1e-12)
    )
    if not predictions_match:
        raise RuntimeError("저장 전후 모델 예측값이 일치하지 않습니다.")

    plot_files, importance_table = save_test_plots(
        test_target,
        predictions,
        final_pipeline,
    )
    plot_files.insert(0, save_comparison_plot(baseline_metrics, tuned_metrics, selected_name))

    numeric_ranges = get_input_ranges(train_features)
    metadata = {
        "model_type": "RandomForestRegressor",
        "model_path": "models/calorie_model.joblib",
        "target": TARGET_NAME,
        "input_features": FEATURES,
        "excluded_features": ["User_ID", "Body_Temp"],
        "gender_categories": sorted(map(str, train_features["Gender"].unique())),
        "numeric_input_ranges": numeric_ranges,
        "training_rows": int(len(train_features)),
        "test_rows": int(test_rows),
        "random_state": RANDOM_STATE,
        "cross_validation": {
            "strategy": cv_name,
            "folds": 5,
            "selection_metric": "R2",
            "selected_model": selected_name,
            "selected_metrics": selected_metrics,
            "baseline_metrics": baseline_metrics,
            "tuned_metrics": tuned_metrics,
        },
        "best_tuned_parameters": best_params,
        "test_metrics": test_metrics,
        "test_r2_target": 0.8,
        "test_r2_target_met": bool(test_metrics["r2"] >= 0.8),
        "feature_importance_interpretation": (
            "Impurity-based model importance; not a causal effect."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    model_size = MODEL_PATH.stat().st_size
    report = write_evaluation_report(
        baseline_metrics,
        tuned_metrics,
        selected_metrics,
        selected_name,
        best_params,
        test_metrics,
        train_features,
        test_rows,
        cv_name,
        importance_table,
        plot_files,
        model_size,
        predictions_match,
    )
    print(report)
    print(f"튜닝 결과 행 수: {len(tuning_results)}")
    return report


if __name__ == "__main__":
    run_tuning_and_evaluation()
