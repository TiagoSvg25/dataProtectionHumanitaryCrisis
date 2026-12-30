from pathlib import Path
import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import databaseConfigurations


def write_folds(folds_df, file_path):
    file_path = Path(file_path)
    os.makedirs(file_path.parent, exist_ok=True)
    folds_df.to_csv(file_path, index=False, encoding="utf-8")


def stratification_algorithm(dataset_d):
    dataset_d = dataset_d.reset_index(drop=True)
    
    labels = dataset_d["group"] + "_" + dataset_d["necessity_high"].astype(str)

    counts = labels.value_counts()

    if counts.min() < databaseConfigurations.N_FOLDS:
        raise ValueError(f"Not enough records to stratify:\n{counts}")
    
    skf = StratifiedKFold(
        n_splits=databaseConfigurations.N_FOLDS, 
        shuffle=True, 
        random_state=databaseConfigurations.SEED_FOLD
    )

    dataset_d["strata"] = -1


    for current_strata, (_, test_index) in enumerate(skf.split(dataset_d,labels)):
        dataset_d.loc[test_index, "strata"] = current_strata


    necessity_group_contengency = pd.crosstab(labels, dataset_d["strata"])

    print(necessity_group_contengency)

    return dataset_d


def prepare_dataset(file_path, dataset_d):
    file_path = Path(file_path)
    folded = stratification_algorithm(dataset_d)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    folded[["id", "strata"]].to_csv(file_path, index=False, encoding="utf-8")

    return folded
    