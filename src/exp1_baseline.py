import pandas as pd
import databaseConfigurations
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import os

OUTPUT_DIR = Path("./experimentResults/FirstExperiment")


def write_folds(dataset_D, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    dataset_D.to_csv(os.path.join(output_dir,"strata_division.csv"),index=False, encoding="utf-8")


def stratification_algorithm(dataset_D):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=databaseConfigurations.SEED_FOLD)
    current_strata = 0

    for _, test_index in skf.split(dataset_D,dataset_D["group_necessity"]):
        dataset_D.loc[test_index,"strata"] = current_strata
        current_strata += 1 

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

    # verification step

    if dataset_D.shape[0] != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError(f"Error the size of the dataset doesn't correspond: {dataset_D.shape[0]}")

    missing_values = dataset_D.isna().sum().sum()

    if missing_values > 0:
        raise ValueError(f"There are missing values present in the dataset: {missing_values}")

    target_variable = "necessity_high"
    stratification_variable = "group"

    return 

    file_path = Path(OUTPUT_DIR / "strata_division.csv")

    if not file_path.exists():
        dataset_D["strata"] = -1
        dataset_D["group_necessity"] = dataset_D[stratification_variable] + "_" + dataset_D[target_variable].astype(str)

        stratification_algorithm(dataset_D)






if __name__ == "__main__":
    experimentOne()

