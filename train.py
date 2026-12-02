"""네 가지 회귀 알고리즘의 교차검증 성능을 비교한다."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from preprocess import RANDOM_STATE, make_preprocessor


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
EXPECTED_FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]
TARGET_NAME = "Calories"
FEATURE_CONFIGS = {
    "Body_Temp included": True,
    "Body_Temp excluded": False,
}


def load_training_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray, int]:
    """기존 분할 파일을 읽고 학습용 변수와 그룹 정보를 검증한다."""
    feature_path = RESULTS_DIR / "train_features.csv"
    target_path = RESULTS_DIR / "train_target.csv"
    group_path = RESULTS_DIR / "train_groups.csv"
    test_feature_path = RESULTS_DIR / "test_features.csv"

    required_paths = [feature_path, target_path, group_path, test_feature_path]
    missing_paths = [path.name for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "필요한 전처리 산출물을 찾을 수 없습니다: "
            + ", ".join(missing_paths)
            + ". 먼저 python preprocess.py를 실행하세요."
        )

    features = pd.read_csv(feature_path)
    targets = pd.read_csv(target_path)
    groups = pd.read_csv(group_path)
    test_row_count = sum(1 for _ in test_feature_path.open(encoding="utf-8")) - 1

    missing_features = [name for name in EXPECTED_FEATURES if name not in features.columns]
    if missing_features:
        raise ValueError(f"학습 독립변수 누락: {', '.join(missing_features)}")
    if "User_ID" in features.columns:
        raise ValueError("User_ID가 예측 변수에 포함되어 있습니다.")
    if list(targets.columns) != [TARGET_NAME]:
        raise ValueError(f"종속변수 파일에는 {TARGET_NAME} 열만 있어야 합니다.")
    if len(features) != len(targets) or len(features) != len(groups):
        raise ValueError("학습 변수, 목표값, 사용자 그룹 파일의 행 수가 일치하지 않습니다.")
    if groups.shape[1] != 1 or groups["group_id"].isna().any():
        raise ValueError("train_groups.csv의 그룹 정보가 올바르지 않습니다.")
    if targets[TARGET_NAME].isna().any():
        raise ValueError("학습 종속변수에 결측값이 있습니다.")

    # Gender는 명시적으로 범주형으로 설정해 원-핫 인코딩 대상임을 보장한다.
    features["Gender"] = features["Gender"].astype("category")
    return features[EXPECTED_FEATURES], targets[TARGET_NAME], groups["group_id"].to_numpy(), test_row_count


def build_estimators() -> dict[str, object]:
    """과제에서 지정한 기본 설정의 네 회귀 알고리즘을 준비한다."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def build_pipeline(features: pd.DataFrame, estimator: object, include_body_temp: bool) -> Pipeline:
    """학습 fold 안에서만 인코딩·대체·스케일링을 적합하는 모델 파이프라인."""
    selected_features = features.copy()
    if not include_body_temp:
        selected_features = selected_features.drop(columns=["Body_Temp"])
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(selected_features, include_body_temp)),
            ("regressor", clone(estimator)),
        ]
    )


def calculate_fold_metrics(
    features: pd.DataFrame,
    target: pd.Series,
    groups: np.ndarray,
) -> tuple[pd.DataFrame, str, int]:
    """8개 모델을 같은 5개 fold에 학습하고 fold별 점수를 계산한다."""
    if len(features) < 5:
        raise ValueError("5-fold 교차검증을 수행하려면 학습 데이터가 5개 이상이어야 합니다.")

    # 한 그룹이 여러 행을 가질 때도 한 fold에만 배치되도록 사용자 그룹 CV를 사용한다.
    unique_groups = np.unique(groups)
    if len(unique_groups) < 5:
        raise ValueError("5-fold 사용자 단위 교차검증을 위해 사용자 그룹이 5개 이상 필요합니다.")
    if pd.Series(groups).duplicated().any():
        splitter = GroupKFold(n_splits=5)
        folds = list(splitter.split(features, target, groups=groups))
        cv_name = "GroupKFold"
    else:
        # 각 사용자 기록이 하나뿐인 데이터에서는 일반 KFold도 사용자 누수가 없다.
        splitter = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        folds = list(splitter.split(features, target))
        cv_name = "KFold"

    fold_rows = []
    estimators = build_estimators()
    for config_name, include_body_temp in FEATURE_CONFIGS.items():
        for model_name, estimator in estimators.items():
            for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
                pipeline = build_pipeline(features, estimator, include_body_temp)
                x_train = features.iloc[train_indices]
                x_validation = features.iloc[validation_indices]
                y_train = target.iloc[train_indices]
                y_validation = target.iloc[validation_indices]

                # 각 fold마다 새 파이프라인을 적합해 검증 fold 정보가 학습 단계로 새지 않게 한다.
                pipeline.fit(x_train, y_train)
                predictions = pipeline.predict(x_validation)
                mse = mean_squared_error(y_validation, predictions)
                fold_rows.append(
                    {
                        "model": model_name,
                        "feature_set": config_name,
                        "fold": fold_number,
                        "r2": r2_score(y_validation, predictions),
                        "mae": mean_absolute_error(y_validation, predictions),
                        "mse": mse,
                        "rmse": float(np.sqrt(mse)),
                    }
                )
            print(f"완료: {model_name} / {config_name}")

    return pd.DataFrame(fold_rows), cv_name, len(folds)


def summarize_metrics(fold_metrics: pd.DataFrame, fold_count: int) -> pd.DataFrame:
    """각 모델의 5개 fold 평균과 표준편차를 하나의 CSV 표로 만든다."""
    metric_names = ["r2", "mae", "mse", "rmse"]
    grouped = fold_metrics.groupby(["model", "feature_set"], sort=False)[metric_names]
    means = grouped.mean().add_suffix("_mean")
    standard_deviations = grouped.std(ddof=1).add_suffix("_std")
    summary = means.join(standard_deviations).reset_index()
    summary.insert(2, "folds", fold_count)
    return summary


def save_comparison_plots(fold_metrics: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    """8가지 조합의 CV 평균과 fold 간 표준편차를 그래프로 저장한다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    model_names = list(build_estimators())
    config_names = list(FEATURE_CONFIGS)
    colors = ["#4C78A8", "#F58518"]
    plot_files = []

    for metric, title, ylabel, filename in [
        ("r2", "Cross-Validation R-squared by Algorithm", "R-squared", "cv_r2_comparison.png"),
        ("mae", "Cross-Validation MAE by Algorithm", "MAE (calories)", "cv_mae_comparison.png"),
        ("rmse", "Cross-Validation RMSE by Algorithm", "RMSE (calories)", "cv_rmse_comparison.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
        positions = np.arange(len(model_names))
        width = 0.36
        for config_index, config_name in enumerate(config_names):
            selected = (
                summary[summary["feature_set"] == config_name]
                .set_index("model")
                .reindex(model_names)
            )
            offset = (config_index - (len(config_names) - 1) / 2) * width
            ax.bar(
                positions + offset,
                selected[f"{metric}_mean"],
                width,
                yerr=selected[f"{metric}_std"],
                capsize=3,
                label=config_name,
                color=colors[config_index],
            )
        ax.set(title=title, xlabel="Regression Algorithm", ylabel=ylabel)
        ax.set_xticks(positions, model_names, rotation=15, ha="right")
        ax.legend(title="Feature set")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / filename, dpi=160)
        plt.close(fig)
        plot_files.append(filename)

    # 한 장에서 체온 변수가 세 주요 오차/설명력 지표에 미치는 차이를 확인한다.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, metric, ylabel, title in zip(
        axes,
        ["r2", "mae", "rmse"],
        ["R-squared", "MAE (calories)", "RMSE (calories)"],
        ["R-squared", "MAE", "RMSE"],
        strict=True,
    ):
        for config_index, config_name in enumerate(config_names):
            selected = (
                summary[summary["feature_set"] == config_name]
                .set_index("model")
                .reindex(model_names)
            )
            positions = np.arange(len(model_names))
            width = 0.36
            offset = (config_index - (len(config_names) - 1) / 2) * width
            ax.bar(
                positions + offset,
                selected[f"{metric}_mean"],
                width,
                yerr=selected[f"{metric}_std"],
                capsize=2,
                label=config_name,
                color=colors[config_index],
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(model_names)), model_names, rotation=30, ha="right")
    axes[0].legend(title="Feature set")
    fig.suptitle("Body Temperature Feature Comparison (Cross-Validation)")
    fig.tight_layout()
    filename = "body_temp_feature_comparison.png"
    fig.savefig(RESULTS_DIR / filename, dpi=160)
    plt.close(fig)
    plot_files.append(filename)
    return plot_files


def write_report(
    summary: pd.DataFrame,
    cv_name: str,
    fold_count: int,
    train_rows: int,
    test_rows: int,
    plot_files: list[str],
) -> str:
    """실제 교차검증 결과와 해석을 한국어 텍스트로 기록한다."""
    ranked = summary.sort_values(
        ["r2_mean", "rmse_mean"],
        ascending=[False, True],
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    by_config = summary.groupby("feature_set")[["r2_mean", "mae_mean", "rmse_mean"]].mean()
    with_temp = by_config.loc["Body_Temp included"]
    without_temp = by_config.loc["Body_Temp excluded"]
    temp_lines = [
        "체온 변수 유무의 알고리즘 평균 비교 (R²는 높을수록, 오차는 낮을수록 유리):",
        f"- 체온 포함: R²={with_temp['r2_mean']:.6f}, MAE={with_temp['mae_mean']:.4f}, RMSE={with_temp['rmse_mean']:.4f}",
        f"- 체온 제외: R²={without_temp['r2_mean']:.6f}, MAE={without_temp['mae_mean']:.4f}, RMSE={without_temp['rmse_mean']:.4f}",
        "알고리즘별 비교 (차이=체온 제외 - 체온 포함):",
    ]
    for model_name in build_estimators():
        included = summary[
            (summary["model"] == model_name)
            & (summary["feature_set"] == "Body_Temp included")
        ].iloc[0]
        excluded = summary[
            (summary["model"] == model_name)
            & (summary["feature_set"] == "Body_Temp excluded")
        ].iloc[0]
        temp_lines.append(
            f"- {model_name}: R² {included['r2_mean']:.6f} → {excluded['r2_mean']:.6f} "
            f"(Δ {excluded['r2_mean'] - included['r2_mean']:+.6f}); "
            f"MAE {included['mae_mean']:.4f} → {excluded['mae_mean']:.4f}; "
            f"RMSE {included['rmse_mean']:.4f} → {excluded['rmse_mean']:.4f}"
        )

    rows = [
        "CalorieFit-AI 머신러닝 교차검증 결과",
        "=" * 48,
        f"학습 데이터: {train_rows:,}행",
        f"테스트 데이터: {test_rows:,}행 (이번 단계에서 점수 계산에 사용하지 않음)",
        f"독립변수 A: {', '.join(EXPECTED_FEATURES)}",
        f"독립변수 B: {', '.join(name for name in EXPECTED_FEATURES if name != 'Body_Temp')}",
        f"종속변수: {TARGET_NAME}",
        f"교차검증: {cv_name}, {fold_count}-fold, random_state={RANDOM_STATE}",
        "범주형 인코딩과 수치형 결측 대체/스케일링은 Pipeline 내부에서 각 학습 fold에만 적합했습니다.",
        "",
        "[알고리즘 원리]",
        "- Linear Regression: 변수의 가중합으로 목표값을 설명하는 직선/초평면을 학습합니다.",
        "- Decision Tree: 조건에 따라 데이터를 나누며 구간별 예측값을 학습합니다.",
        "- Random Forest: 여러 결정 트리를 서로 다른 표본/특징으로 학습하고 예측을 평균합니다.",
        "- Gradient Boosting: 앞선 트리의 오차를 다음 트리가 순차적으로 보정하도록 결합합니다.",
        "",
        "[8개 모델 교차검증 성능: 평균 ± 표준편차]",
        "R²는 결정계수이며 분류 정확도와 다릅니다. MAE, RMSE의 단위는 Calories입니다.",
    ]
    for _, row in summary.iterrows():
        rows.append(
            f"- {row['model']} / {row['feature_set']}: "
            f"R² {row['r2_mean']:.6f} ± {row['r2_std']:.6f}; "
            f"MAE {row['mae_mean']:.4f} ± {row['mae_std']:.4f}; "
            f"MSE {row['mse_mean']:.4f} ± {row['mse_std']:.4f}; "
            f"RMSE {row['rmse_mean']:.4f} ± {row['rmse_std']:.4f}"
        )
    rows.extend(
        [
            "",
            "[교차검증 기준 최고 조합]",
            f"- {best['model']} / {best['feature_set']}",
            f"- 평균 R²={best['r2_mean']:.6f}, 평균 MAE={best['mae_mean']:.4f}, 평균 RMSE={best['rmse_mean']:.4f}",
            "",
            "[체온 변수 포함/제외 비교]",
            *temp_lines,
            "실제 사용자 입력 편의성을 고려해 체온 제외 모델을 우선 후보로 둡니다. 최종 선택은 다음 단계의 튜닝과 별도 테스트 평가 후 확정해야 합니다.",
            "",
            "[성능 목표 관련]",
            "과제 목표는 최종 테스트 데이터의 R² 0.8 이상입니다. 이번 단계에서는 테스트 평가를 수행하지 않았으므로 목표 달성 여부를 확정할 수 없습니다.",
            f"가장 높은 학습 내부 교차검증 평균 R²는 {best['r2_mean']:.6f}이며, 테스트 성능이나 최종 일반화 성능과 동일하다고 볼 수 없습니다.",
            "",
            "[생성한 그래프]",
            *[f"- results/{filename}" for filename in plot_files],
            "",
            "하이퍼파라미터 튜닝, 최종 테스트 평가, 모델 저장은 수행하지 않았습니다.",
        ]
    )
    report = "\n".join(rows) + "\n"
    (RESULTS_DIR / "model_comparison.txt").write_text(report, encoding="utf-8")
    return report


def run_training() -> tuple[pd.DataFrame, str]:
    """기존 학습 분할로 8가지 모델을 교차검증하고 결과물을 만든다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    features, target, groups, test_rows = load_training_data()
    fold_metrics, cv_name, fold_count = calculate_fold_metrics(features, target, groups)
    summary = summarize_metrics(fold_metrics, fold_count)
    summary.to_csv(RESULTS_DIR / "model_comparison.csv", index=False, float_format="%.8f")
    plots = save_comparison_plots(fold_metrics, summary)
    report = write_report(
        summary,
        cv_name,
        fold_count,
        len(features),
        test_rows,
        plots,
    )
    return summary, report


if __name__ == "__main__":
    comparison, report_text = run_training()
    print(comparison.to_string(index=False))
    print(f"\n{report_text}")
