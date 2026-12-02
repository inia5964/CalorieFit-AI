"""실제 CSV 데이터를 읽고 여러 파일을 사용자 ID로 결합하는 공통 함수."""

from pathlib import Path

import pandas as pd


def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """data 폴더의 CSV 파일을 읽고, 여러 파일이면 User_ID로 병합한다."""
    csv_paths = sorted(path for path in data_dir.glob("*.csv") if path.is_file())
    if not csv_paths:
        raise FileNotFoundError(f"CSV 데이터 파일을 찾을 수 없습니다: {data_dir}")

    frames = [pd.read_csv(path) for path in csv_paths]
    if len(frames) == 1:
        return frames[0], csv_paths

    # 여러 표를 사용자 단위로 안전하게 결합하려면 각 표에서 사용자 ID가 유일해야 한다.
    for path, frame in zip(csv_paths, frames, strict=True):
        if "User_ID" not in frame.columns:
            raise ValueError(f"{path.name}에 User_ID 열이 없어 사용자 기준 병합을 할 수 없습니다.")
        if frame["User_ID"].duplicated().any():
            raise ValueError(
                f"{path.name}에 중복 User_ID가 있습니다. 행을 임의로 결합하면 "
                "다대다 조인이 될 수 있어 자동 병합을 중단합니다."
            )

    merged = frames[0]
    for path, frame in zip(csv_paths[1:], frames[1:], strict=True):
        overlap = (set(merged.columns) & set(frame.columns)) - {"User_ID"}
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(
                f"{path.name}과 기존 데이터에 User_ID 외 공통 열({names})이 있습니다. "
                "열 의미가 모호해 자동 병합을 중단합니다."
            )
        merged = merged.merge(
            frame,
            on="User_ID",
            how="outer",
            validate="one_to_one",
        )
    return merged, csv_paths
