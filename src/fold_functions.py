from pathlib import Path
import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import databaseConfigurations


def write_folds(folds_df, file_path):
    file_path = Path(file_path)
    os.makedirs(file_path.parent, exist_ok=True)
    folds_df.to_csv(file_path, index=False, encoding="utf-8")


def stratification_algorithm(dataset_D, file_path):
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

    write_folds(dataset_D[["id", "strata"]], file_path)


def prepare_dataset(file_path, dataset_D):
    file_path = Path(file_path)

    if not file_path.exists():
        stratification_algorithm(dataset_D, file_path)

    fold_dataset = pd.read_csv(file_path)
    
    if not {"id", "strata"}.issubset(fold_dataset.columns):
        raise ValueError("Error: the fold dataset doesn't contain the columns id and strata")
     
    merged_df = dataset_D.merge(fold_dataset[["id","strata"]], on="id", how="inner", validate="one_to_one")

    if len(merged_df) != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError("Error merging: size of the merged df doesn't match the original dataset")
    
    merged_df["strata"] = merged_df["strata"].astype(int)
    expected_folds = set(range(databaseConfigurations.N_FOLDS))
    if set(merged_df["strata"].unique()) != expected_folds:
        raise ValueError("Invalid fold values after merging strata_division.csv")

    return merged_df
        
    