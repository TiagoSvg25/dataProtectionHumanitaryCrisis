import pandas as pd
import databaseConfigurations
from sklearn.model_selection import StratifiedKFold
from diagnostic_granularity import build_cell_table, cellMetrics, allocation_metrics
from pathlib import Path
import os

OUTPUT_DIR = Path("./experimentResults/FirstExperiment")


def write_folds(dataset_D, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    dataset_D.to_csv(os.path.join(output_dir,"strata_division.csv"),index=False, encoding="utf-8")


def stratification_algorithm(dataset_D):
    dataset_D = dataset_D.copy().reset_index(drop=True)
    
    dataset_D["group_necessity"] = dataset_D["group"] + "_" + dataset_D["necessity_high"].astype(str)
    dataset_D["strata"] = -1
    skf = StratifiedKFold(n_splits=databaseConfigurations.N_FOLDS, shuffle=True, random_state=databaseConfigurations.SEED_FOLD)

    strata_column = dataset_D.columns.get_loc("strata")

    for current_strata, (_, test_index) in enumerate(skf.split(dataset_D,dataset_D["group_necessity"])):
        dataset_D.iloc[test_index,strata_column] = current_strata

    count_minus = len(dataset_D[dataset_D["strata"] == -1])

    if count_minus != 0:
        raise ValueError(f"There are still -1 in the dataset: {count_minus}")

    df_fold = dataset_D["strata"].value_counts().sort_index()

    print(df_fold)

    necessity_group_contengency = pd.crosstab(dataset_D["group_necessity"], dataset_D["strata"])

    print(necessity_group_contengency)

    write_folds(dataset_D[["id", "strata"]])




def experimentOne():
    dataset_D = pd.read_csv("../database/dataset_D.csv")

    # load dataset and verifications

    if dataset_D.shape[0] != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError(f"Error the size of the dataset doesn't correspond: {dataset_D.shape[0]}")

    missing_values = dataset_D.isna().sum().sum()

    if missing_values > 0:
        raise ValueError(f"There are missing values present in the dataset: {missing_values}")

    # 
    baseline_cell = build_cell_table(dataset_D, databaseConfigurations.CELL_COLUMNS)

    baseline_metrics = cellMetrics(baseline_cell,dataset_D,databaseConfigurations.IND_CELL)

    baseline_allocation_metrics, baseline_ordered_cell = allocation_metrics(baseline_cell, databaseConfigurations.CELL_COLUMNS)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    baseline_ordered_cell.to_csv(
        OUTPUT_DIR / "baseline_ordered_cells.csv", index=False, encoding="utf-8"
    )
    print(baseline_allocation_metrics)

    file_path = OUTPUT_DIR / "strata_division.csv"

    if not file_path.exists():
        stratification_algorithm(dataset_D)


    fold_dataset = pd.read_csv(file_path)

    if not {"id", "strata"}.issubset(fold_dataset.columns):
        raise ValueError("Error: the fold dataset doesn't contain the columns id and strata")


    merged_df = dataset_D.merge(fold_dataset, on="id", how="inner", validate="one_to_one")

    if len(merged_df) != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError("Error merging: size of the merged df doesn't match the original dataset")

    expected_folds = set(range(databaseConfigurations.N_FOLDS))
    if merged_df["strata"].isna().any() or set(merged_df["strata"].unique()) != expected_folds:
        raise ValueError("Invalid fold values after merging strata_division.csv")
    


if __name__ == "__main__":
    experimentOne()

