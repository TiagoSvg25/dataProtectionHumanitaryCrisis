import pandas as pd
import databaseConfigurations
from pathlib import Path
import os

OUTPUT_DIR = Path("./experimentResults/GranularityDiagnosis")

def build_csv(metrics_structure, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    rows = []

    for scenario_name, data in metrics_structure.items():
        row = {"scenario": scenario_name}

        m = data["metrics"]
        if "grid" in m:
            for k, v in m["grid"].items():
                row[f"grid_{k}"] = v

        for scope in ["global", "minority p", "minority r"]:
            prefix = scope.replace(" ", "_")
            for k, v in m[scope].items():
                row[f"{prefix}_{k}"] = v

        alloc = data["allocation"]
        row["budget"] = alloc["budget"]
        row["urgent_helped"] = alloc["urgent_helped"]
        row["false_alarms"] = alloc["false_alarms"]
        row["precision"] = alloc["precision"]

        for group_name, grp_row in alloc["by_group"].iterrows():
            prefix = str(group_name).lower().replace(" ", "_")
            for col in ["allocated", "urgent_helped", "n_high", "recall"]:
                row[f"{prefix}_{col}"] = float(grp_row[col])

        rows.append(row)

    df = pd.DataFrame(rows)
    output_path = Path(output_dir) / "granularity_summary.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Result stored on: {output_path}")
    return df


def build_cell_table(dataset_D, scenario):
    cell = dataset_D.groupby(scenario)["necessity_high"].agg(
        n_total="count",
        n_high="sum"
    ).reset_index()

    cell["n_low"] = cell["n_total"] - cell["n_high"]
    cell["rate"] = cell["n_high"] / cell["n_total"]

    expected_high = int(dataset_D["necessity_high"].sum())

    if cell["n_total"].sum() != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError("Error building cells: the total size of the dataset is wrong")

    if cell["n_high"].sum() != expected_high:
        raise ValueError("Error building cells: the total value of high necessity is wrong")

    return cell

def subsetMetrics(sub):
    num_cells = sub.shape[0]
    total_people = int(sub["n_total"].sum())

    number_of_one = int((sub["n_total"] == 1).sum())
    number_below_five = int((sub["n_total"] < 5).sum())
    number_below_ten = int((sub["n_total"] < 10).sum())
    people_below_five = int(sub.loc[sub["n_total"] < 5, "n_total"].sum())

    is_homog = (sub["n_high"] == 0) | (sub["n_high"] == sub["n_total"])
    n_homog = int(is_homog.sum())
    people_homog = int(sub.loc[is_homog, "n_total"].sum())

    return {
        "occupied_cells": num_cells,
        "total_people": total_people,
        "median": float(sub["n_total"].median()) if num_cells else 0.0,
        "number_of_exactly_one": number_of_one,
        "percentage_of_exactly_one": (number_of_one / num_cells * 100) if num_cells else 0.0,
        "number_below_five": number_below_five,
        "percentage_below_five": (number_below_five / num_cells * 100) if num_cells else 0.0,
        "people_below_five": people_below_five,
        "percentage_people_below_five": (people_below_five / total_people * 100) if total_people else 0.0,
        "number_below_ten": number_below_ten,
        "percentage_below_ten": (number_below_ten / num_cells * 100) if num_cells else 0.0,
        "homogeneous_cells": n_homog,
        "percentage_homogeneous_cells": (n_homog / num_cells * 100) if num_cells else 0.0, 
        "people_homogeneous": people_homog,
        "percentage_people_homogeneous": (people_homog / total_people * 100) if total_people else 0.0
    }
    

def cellMetrics(selectedCell, dataset_D = None, independent_columns=None):
    metrics = {
        "global": subsetMetrics(selectedCell),
        "minority p": subsetMetrics(selectedCell[selectedCell["group"] == "Minority P"]),
        "minority r": subsetMetrics(selectedCell[selectedCell["group"] == "Minority R"])
    }

    if dataset_D is not None and independent_columns is not None:
        grid_size = int(dataset_D[independent_columns].nunique().prod())
        occupied = len(selectedCell)
        empty = grid_size - occupied
        metrics["grid"] = {
            "theoretical_grid": grid_size,
            "occupied_cells": occupied,
            "empty_cells": empty,
            "percentage_empty": (empty / grid_size * 100) if grid_size else 0.0
        }


    return metrics


def allocation_metrics(selectedCell, scenario):
    budget = databaseConfigurations.HUMANITARIAN_BUDGET

    ordered_cell = selectedCell.sort_values(
        by=["rate","n_high","n_total"] + scenario, ascending=[False,False, False] + [True] * len(scenario)
    ).reset_index(drop=True)
    
    used_budget = 0
    allocated = []

    for _,row in ordered_cell.iterrows():
        remaining = budget - used_budget
        if remaining <= 0:
            allocated.append(0)
        else:
            give_humanitarian_help = min(remaining, int(row["n_total"]))
            allocated.append(give_humanitarian_help)
            used_budget += give_humanitarian_help
    

    ordered_cell["allocated"] = allocated
    ordered_cell["urgent_helped"] = ordered_cell["allocated"] * ordered_cell["rate"]
    ordered_cell["false_alarms"] = ordered_cell["allocated"] - ordered_cell["urgent_helped"]

    if int(ordered_cell["allocated"].sum()) != budget:
        raise ValueError(f"Allocation mismatch: {ordered_cell["allocated"].sum()} != {budget}")

    total_helped = float(ordered_cell["urgent_helped"].sum())
    total_false_alarms = float(ordered_cell["false_alarms"].sum())

    by_group = ordered_cell.groupby("group")[["allocated", "urgent_helped","n_high"]].sum()
    by_group["recall"] = by_group["urgent_helped"] / by_group["n_high"]

    return {
        "budget": budget,
        "urgent_helped": total_helped,
        "false_alarms": total_false_alarms,
        "precision": total_helped / budget,
        "by_group": by_group
    }

def selectCells(dataset_D,scenarioA, scenarioB, scenarioC):
    indepA = ["municipality", "group", "age_group", "gender", "shelter", "document_status"]
    indepB = ["municipality", "group", "age_group", "shelter", "document_status"]
    indepC = ["region", "group", "age_group", "gender", "shelter", "document_status"]
    cellA = build_cell_table(dataset_D,scenarioA)
    cellB = build_cell_table(dataset_D,scenarioB)
    cellC = build_cell_table(dataset_D,scenarioC)

    return {
        "A": {
            "metrics": cellMetrics(cellA, dataset_D, indepA),
            "allocation": allocation_metrics(cellA,scenarioA)
        },
        "B": {
            "metrics": cellMetrics(cellB, dataset_D, indepB),
            "allocation": allocation_metrics(cellB,scenarioB)
        },
        "C":{
            "metrics": cellMetrics(cellC, dataset_D, indepC),
            "allocation": allocation_metrics(cellC,scenarioC)
        }
    }


def diagnosticCells():
    dataset_D = pd.read_csv("../database/dataset_D.csv")

    if dataset_D.shape[0] != databaseConfigurations.SAMPLE_SIZE:
        raise ValueError(f"Mismatch on the size of the dataset: {dataset_D.shape[0]} != {databaseConfigurations.SAMPLE_SIZE}")

    cells_scenarioA = ["macroregion", "region", "municipality", "group", "age_group", "gender", "shelter", "document_status"]
    cells_scenarioB = ["macroregion", "region", "municipality", "group", "age_group", "shelter", "document_status"]
    cells_scenarioC = ["macroregion", "region", "group", "age_group", "gender", "shelter", "document_status"]
    
    metricsScenario = selectCells(dataset_D, cells_scenarioA, cells_scenarioB, cells_scenarioC) 

    build_csv(metricsScenario)



if __name__ == "__main__":
    diagnosticCells()