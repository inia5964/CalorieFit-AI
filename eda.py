"""실제 운동 데이터셋의 탐색적 분석과 시각화를 수행한다."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_utils import load_dataset


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"


def find_iqr_outliers(data: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """IQR 기준으로 변수별 이상치 개수와 경계값을 계산한다."""
    results = {}
    for column in columns:
        values = data[column].dropna()
        if values.empty:
            continue
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())
        results[column] = {
            "count": count,
            "lower": float(lower),
            "upper": float(upper),
        }
    return results


def make_plots(data: pd.DataFrame, numeric_columns: list[str]) -> list[str]:
    """요청된 다섯 종류의 그래프를 results 폴더에 저장한다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved_files = []

    if "Calories" in data.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=data, x="Calories", bins=30, kde=True, ax=ax)
        ax.set(title="Calories Burned Distribution", xlabel="Calories", ylabel="Frequency")
        fig.tight_layout()
        path = RESULTS_DIR / "calories_distribution.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_files.append(path.name)

    for feature, filename, title, xlabel in [
        ("Duration", "duration_vs_calories.png", "Exercise Duration vs Calories", "Duration (minutes)"),
        ("Heart_Rate", "heart_rate_vs_calories.png", "Heart Rate vs Calories", "Heart Rate (bpm)"),
    ]:
        if feature in data.columns and "Calories" in data.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.scatterplot(data=data, x=feature, y="Calories", alpha=0.45, s=22, ax=ax)
            ax.set(title=title, xlabel=xlabel, ylabel="Calories")
            fig.tight_layout()
            path = RESULTS_DIR / filename
            fig.savefig(path, dpi=150)
            plt.close(fig)
            saved_files.append(path.name)

    # User_ID는 순서형 측정값이 아니라 식별자이므로 상관관계 그림에서 제외한다.
    heatmap_columns = [column for column in numeric_columns if column != "User_ID"]
    if len(heatmap_columns) >= 2:
        fig, ax = plt.subplots(figsize=(10, 8))
        correlation = data[heatmap_columns].corr(numeric_only=True)
        sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Numeric Feature Correlation")
        fig.tight_layout()
        path = RESULTS_DIR / "correlation_heatmap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_files.append(path.name)

    box_columns = [
        column
        for column in ["Duration", "Heart_Rate", "Body_Temp", "Calories"]
        if column in numeric_columns
    ]
    if box_columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=data[box_columns], orient="h", ax=ax)
        ax.set(title="Outlier Check for Key Variables", xlabel="Value", ylabel="Variable")
        fig.tight_layout()
        path = RESULTS_DIR / "key_variables_boxplot.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_files.append(path.name)

    return saved_files


def run_eda() -> str:
    """데이터를 분석하고 실제 계산 결과를 텍스트 파일로 기록한다."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data, source_paths = load_dataset(DATA_DIR)
    duplicate_count = int(data.duplicated().sum())
    missing = data.isna().sum()
    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    categorical_columns = data.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()

    lines = [
        "CalorieFit-AI 탐색적 데이터 분석 결과",
        "=" * 48,
        f"사용 파일: {', '.join(path.name for path in source_paths)}",
        f"전체 데이터 크기: {len(data):,}행 × {len(data.columns):,}열",
        f"변수명: {', '.join(map(str, data.columns))}",
        "",
        "[변수별 자료형]",
    ]
    lines.extend(f"- {column}: {dtype}" for column, dtype in data.dtypes.items())

    lines.extend(["", "[변수별 결측치 개수]"])
    lines.extend(f"- {column}: {int(count):,}" for column, count in missing.items())
    lines.append(f"전체 결측 셀 수: {int(missing.sum()):,}")
    lines.extend(["", f"완전히 중복된 행 개수: {duplicate_count:,}"])

    lines.extend(["", "[수치형 변수 요약 통계]"])
    if numeric_columns:
        summary = data[numeric_columns].agg(["mean", "std", "min", "max"]).T
        lines.extend(
            f"- {column}: 평균={row['mean']:.6g}, 표준편차={row['std']:.6g}, "
            f"최솟값={row['min']:.6g}, 최댓값={row['max']:.6g}"
            for column, row in summary.iterrows()
        )
    else:
        lines.append("수치형 변수가 없습니다.")

    lines.extend(["", "[범주형 변수 구성]"])
    if categorical_columns:
        for column in categorical_columns:
            counts = data[column].value_counts(dropna=False)
            composition = ", ".join(f"{value!r}: {count:,}" for value, count in counts.items())
            lines.append(f"- {column}: {composition}")
    else:
        lines.append("범주형 변수가 없습니다.")

    outlier_columns = [column for column in numeric_columns if column != "User_ID"]
    outliers = find_iqr_outliers(data, outlier_columns)
    lines.extend(["", "[IQR 기준 이상치 확인]"])
    lines.append("기준: Q1 - 1.5×IQR 미만 또는 Q3 + 1.5×IQR 초과")
    for column, values in outliers.items():
        lines.append(
            f"- {column}: {values['count']:,}개 "
            f"(하한={values['lower']:.6g}, 상한={values['upper']:.6g})"
        )
    lines.append("이 단계에서는 이상치를 자동으로 제거하거나 값을 변경하지 않았습니다.")
    lines.append("User_ID는 식별자이므로 이상치 및 예측 변수 분석에서 제외했습니다.")

    lines.extend(["", "[수치형 변수와 Calories의 상관관계 (Pearson)]"])
    if "Calories" in data.columns and numeric_columns:
        correlations = data[numeric_columns].corr(numeric_only=True)["Calories"].dropna()
        for column, value in correlations.items():
            note = " (식별자이므로 해석에 사용하지 않음)" if column == "User_ID" else ""
            lines.append(f"- {column}: {value:.6f}{note}")
        relevant = correlations.drop(labels=["Calories", "User_ID"], errors="ignore")
        if not relevant.empty:
            top = relevant.reindex(relevant.abs().sort_values(ascending=False).index)
            lines.append(
                "가장 절대 상관계수가 큰 변수: "
                f"{top.index[0]} ({top.iloc[0]:.6f})"
            )
    else:
        lines.append("Calories 열이 없거나 비교할 수치형 변수가 없습니다.")

    lines.extend(
        [
            "",
            "[데이터셋 한계]",
            "현재 CSV에는 운동 종류, 운동 날짜/시간, 운동 강도, 측정 장비 및 표본 모집 방법 정보가 없습니다.",
            "따라서 상관관계는 인과관계로 해석할 수 없으며 다른 모집단에 일반화하기 어렵습니다.",
        ]
    )

    plot_files = make_plots(data, numeric_columns)
    lines.extend(["", "[생성한 그래프]"])
    lines.extend(f"- results/{filename}" for filename in plot_files)
    report = "\n".join(lines) + "\n"
    report_path = RESULTS_DIR / "eda_summary.txt"
    report_path.write_text(report, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(run_eda())
