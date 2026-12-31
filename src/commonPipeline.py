from decimal import Decimal 
import pandas as pd
import itertools
import numpy as np
import databaseConfigurations
from databaseGenerator import largest_remainder, calculateDistribution, calculateGroupDistribution
from diagnostic_granularity import lam_folder_name, build_cell_table, allocation_metrics

def build_valid_domain(columns):
    geo_rows = []

    for zone, regions in databaseConfigurations.PCT_ZONE.items():
        for region in regions:
            for mun in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION[region]:
                geo_rows.append((zone, region, mun))

    ages = sorted({age for age_dict in databaseConfigurations.AGE_GROUP.values() for age in age_dict})
    groups = list(databaseConfigurations.GROUP_SIZES.keys())

    full_rows = [
        (z, r, m, g, a, s, d)
        for (z, r, m), g, a, s, d in itertools.product(
            geo_rows, groups, ages, databaseConfigurations.SHELTER, databaseConfigurations.DOCUMENT_STATUS
        )
    ]

    base_cols = [
        "macroregion",
        "region",
        "municipality",
        "group",
        "age_group",
        "shelter",
        "document_status",
    ]

    domain_df = pd.DataFrame(full_rows, columns=base_cols)

    return (
        domain_df[columns]
        .drop_duplicates()
        .sort_values(columns)
        .reset_index(drop=True)
    )


def supressed_allocation_metrics(supressedCell,cellColumns, missing_policy=databaseConfigurations.MISSING_CELL_POLICY, budget=databaseConfigurations.HUMANITARIAN_BUDGET):
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError(f"budget must be a non-negative integer, got {budget}")
    
    total_available = int(supressedCell["true_n_total"].sum())
    if budget > total_available:
        raise ValueError(
            f"budget ({budget}) exceeds total population ({total_available})"
        )

    supressedCell = supressedCell.copy()

    supressedCell["rank_rate"] = supressedCell["sup_rate"]

    # policy of replace nan values
    if missing_policy == "zero":
        supressedCell["rank_rate"] = supressedCell["sup_rate"].fillna(0)
    elif missing_policy == "global":
        global_rate = supressedCell["true_n_high"].sum() / supressedCell["true_n_total"].sum()
        supressedCell["rank_rate"] = supressedCell["sup_rate"].fillna(global_rate)

    elif missing_policy == "group":
        by_group = supressedCell.groupby("group")
        group_rate = (by_group["true_n_high"].transform("sum") / by_group["true_n_total"].transform("sum"))
        supressedCell["rank_rate"] = supressedCell["sup_rate"].fillna(group_rate)

    else:
        raise ValueError("Error no missing policy attributed")


    ordered_cell = supressedCell.sort_values(
        by=["rank_rate","sup_n_high","sup_n_total"] + list(cellColumns), ascending=[False,False, False] + [True] * len(cellColumns),
        na_position="last"
    ).reset_index(drop=True)
    
    used_budget = 0
    allocated = []

    for _,row in ordered_cell.iterrows():
        remaining = budget - used_budget
        if remaining <= 0:
            allocated.append(0)
        else:
            give_humanitarian_help = min(remaining, int(row["true_n_total"]))
            allocated.append(give_humanitarian_help)
            used_budget += give_humanitarian_help
    

    ordered_cell["allocated"] = allocated
    ordered_cell["urgent_helped"] = np.where(
        ordered_cell["allocated"] == 0,
        0.0,
        ordered_cell["allocated"] * ordered_cell["true_rate"],
    )

    ordered_cell["false_alarms"] = ordered_cell["allocated"] - ordered_cell["urgent_helped"]

    if int(ordered_cell["allocated"].sum()) != budget:
        raise ValueError(f"Allocation mismatch: {ordered_cell['allocated'].sum()} != {budget}")

    total_helped = float(ordered_cell["urgent_helped"].sum())
    total_false_alarms = float(ordered_cell["false_alarms"].sum())

    by_group_df = ordered_cell.groupby("group")[["allocated", "urgent_helped","true_n_high"]].sum()
    by_group_df["recall"] = np.where(
        by_group_df["true_n_high"] > 0,
        by_group_df["urgent_helped"] / by_group_df["true_n_high"],
        0.0
    )

    by_group = {
        group: {
            "allocated": int(vals["allocated"]),
            "urgent_helped": float(vals["urgent_helped"]),
            "n_high": int(vals["true_n_high"]),
            "recall": float(vals["recall"]),
        }
        for group, vals in by_group_df.iterrows()
    }

    summary =  {
        "budget": budget,
        "urgent_helped": total_helped,
        "false_alarms": total_false_alarms,
        "precision": total_helped / budget,
        "by_group": by_group
    }

    return summary, ordered_cell




def build_cell_table(dataset_D, scenario, include_empty=True):
    if not scenario or not isinstance(scenario, (list, tuple)):
        raise ValueError(f"scenario must be a non-empty list or tuple of column names")

    scenario = list(scenario)
    if len(scenario) != len(set(scenario)):
        raise ValueError(f"Duplicate columns in scenario: {scenario}")

    missing_cols = set(scenario) - set(dataset_D.columns)
    if missing_cols:
        raise ValueError(f"Columns not found in dataset: {missing_cols}")

    if "necessity_high" not in dataset_D.columns:
        raise ValueError("Column 'necessity_high' not found in dataset")
    
    cell = dataset_D.groupby(scenario, dropna=False, sort=True)["necessity_high"].agg(
        n_total="count",
        n_high="sum"
    ).reset_index()

    if include_empty:
        invalid_domain_cols = set(scenario) - set(databaseConfigurations.CELL_COLUMNS)
        if invalid_domain_cols:
            raise ValueError(
                f"include_empty=True only supports CELL_COLUMNS, got: {invalid_domain_cols}"
            )
        domain = build_valid_domain(scenario)
        cell = domain.merge(cell, on=scenario, how="left")
        cell["n_total"] = cell["n_total"].fillna(0).astype(int)
        cell["n_high"] = cell["n_high"].fillna(0).astype(int)

    cell["n_low"] = cell["n_total"] - cell["n_high"]
    cell["rate"] = np.where(
        cell["n_total"] > 0,
        cell["n_high"] / cell["n_total"],
        np.nan
    )

    expected_high = int(dataset_D["necessity_high"].sum())

    if cell["n_total"].sum() != len(dataset_D):
        raise ValueError("Error building cells: the total size of the dataset is wrong")

    if cell["n_high"].sum() != expected_high:
        raise ValueError("Error building cells: the total value of high necessity is wrong")

    if int(cell["n_low"].sum()) != len(dataset_D) - expected_high:
        raise ValueError("Error building cells: the total value of low necessity is wrong")

    if (cell["n_low"] < 0).any():
        raise ValueError("Error building cells: negative n_low detected")

    return cell




def check_matched_counts(actual_series, expected_counts, label):
    actual_counts = {}

    for k, count in actual_series.value_counts().items():
        actual_counts[k] = int(count)

    if actual_counts != expected_counts:
        raise ValueError(
            f"Count mismatch in {label}: expected={expected_counts}, got {actual_counts}"
        ) 


def load_and_validate_dataset(dataset_path, size, lam=None, id_prefix=None):
    dataset = pd.read_csv(dataset_path, dtype={"id": str})

    if len(dataset) != size:
        raise ValueError(f"Error: the size of dataset_D doesn't match")

    # schema and order of columns verification

    required_columns = (
        {"id", "group", "necessity_high"} 
        | set(databaseConfigurations.CELL_COLUMNS) 
        | set(databaseConfigurations.RISK_QI_COLUMNS)
    )


    missing_cols = required_columns - set(dataset.columns)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")


    # missing values and duplicated id's 

    missing_values = dataset.isna().sum().sum()

    if missing_values > 0:
        raise ValueError(f"There are missing values present in the dataset: {missing_values}")

    if not dataset["id"].is_unique:
        raise ValueError("Duplicate IDs found in dataset_D")

    if id_prefix is not None:
        bad_ids = ~dataset["id"].str.startswith(f"{id_prefix}_")
        if bad_ids.any():
            raise ValueError(f"IDs do not match prefix dataset: '{id_prefix}_' ({int(bad_ids.sum())} invalid rows")

    # types and permitted domains

    if (not pd.api.types.is_integer_dtype(dataset["necessity_high"]) or pd.api.types.is_bool_dtype(dataset["necessity_high"])):
        raise ValueError(
            f"necessity_high must be integer 0/1, got dtype={dataset['necessity_high'].dtype}"
        )

    invalid_urgency = set(dataset["necessity_high"].unique()) - {0, 1}

    if invalid_urgency:
        raise ValueError(f"Invalid values in column necessity high: {invalid_urgency}")

    region_to_zone = {}

    for zone, regions in databaseConfigurations.PCT_REGION.items():
        for region in regions:
            region_to_zone[region] = zone

    mun_to_region = {}

    for region, municipalities in databaseConfigurations.PCT_MUNICIPALITY_IN_REGION.items():
        for mun in municipalities:
            mun_to_region[mun] = region

    valid_ages = set()

    for age_group in databaseConfigurations.AGE_GROUP.values():
        for age in age_group:
            valid_ages.add(age)

    domains = {
        "macroregion": set(databaseConfigurations.PCT_ZONE),
        "region": set(region_to_zone),
        "municipality": set(mun_to_region),
        "group": set(databaseConfigurations.GROUP_SIZES),
        "age_group": valid_ages,
        "gender": set(databaseConfigurations.PCT_GENDER),
        "shelter": set(databaseConfigurations.SHELTER),
        "document_status": set(databaseConfigurations.DOCUMENT_STATUS)
    }

    for column, allowed in domains.items():
        invalid = set(dataset[column].unique()) - allowed

        if invalid:
            raise ValueError(f"Invalid values in {column}: {invalid}")

    #geographic hierarchy validation

    expected_zones = dataset["region"].map(region_to_zone)

    if (dataset["macroregion"] != expected_zones).any():
        bad = int((dataset["macroregion"] != expected_zones).sum())
        raise ValueError(f"Inconsistent macroregion/region hierarchy in {bad} rows")

    expected_regions = dataset["municipality"].map(mun_to_region)
    if(dataset["region"] != expected_regions).any():
        bad = int((dataset["region"] != expected_regions).sum())
        raise ValueError(f"Inconsistent region/municipality hierarchy in {bad} rows")


    #exact amount of values for the distribution of the values

    zone_counts, region_counts, mun_counts = calculateDistribution(size)
    region_group_counts = calculateGroupDistribution(size,region_counts)

    check_matched_counts(dataset["macroregion"], zone_counts, "macroregion")
    check_matched_counts(dataset["region"], region_counts, "region")
    check_matched_counts(dataset["municipality"], mun_counts, "municipality")

    expected_group_counts = {}

    for g, region_dict in region_group_counts.items():
        expected_group_counts[g] = sum(region_dict.values())

    check_matched_counts(dataset["group"], expected_group_counts, "group")

    actual_rg = {}
    expected_rg = {}

    for (g,r), c in dataset.groupby(["group", "region"]).size().items():
        actual_rg[(g,r)] = int(c)

    for g, reg_dict in region_group_counts.items():
        for r, c in reg_dict.items():
            expected_rg[(g, r)] = int(c)
                
    if actual_rg != expected_rg:
        raise ValueError(
            f"Count mismatch in (group, region): expected={expected_rg}, got={actual_rg}"
        )

    # exact amount of value when focus_municipality is used 
    if lam is not None:
        lam_dec = Decimal(str(lam))
        if not (Decimal("0") <= lam_dec <= Decimal("1")):
            raise ValueError(f"lam must be in [0,1], got {lam}")

        for group, region_map in databaseConfigurations.FOCUS_MUNICIPALITY.items():
            for region, focus_municipality in region_map.items():
                base_probs = databaseConfigurations.PCT_MUNICIPALITY_IN_REGION[region]
                mixed_probs = {}

                for mun, prob in base_probs.items():
                    mixed_probs[mun] = (Decimal("1") - lam_dec) * Decimal(str(prob)) + (lam_dec if mun == focus_municipality else Decimal("0"))

                expected_focus = largest_remainder(
                    region_group_counts[group][region], mixed_probs
                )
                sub = dataset[
                    (dataset["group"] == group) & (dataset["region"] == region)
                ]
                check_matched_counts(sub["municipality"],expected_focus,f"focus ({group}, {region}, lam={lam})")

            
    return dataset

