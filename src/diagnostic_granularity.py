import pandas as pd
import databaseConfigurations
from pathlib import Path
import os
import matplotlib.pyplot as plt
import numpy as np
from databaseGenerator import lam_folder_name
import commonPipeline

OUTPUT_DIR = Path("./experimentResults/GranularityDiagnosis")

def build_graphics(result_df, output_dir=OUTPUT_DIR):
    x = np.arange(len(result_df))
    bar_width = 0.25

    #first graphic: percentage_below_five
    fig, ax = plt.subplots(figsize=(8,5))


    bars_global = plt.bar(x-bar_width, result_df["global_percentage_people_below_five"], bar_width, label="Global", color="#4C78A8")
    bars_p = plt.bar(x, result_df["minority_p_percentage_people_below_five"], bar_width, label="Minority P", color="#F58518")
    bars_r = plt.bar(x+bar_width, result_df["minority_r_percentage_people_below_five"], bar_width, label="Minority R", color="#E45756")

    for bars in (bars_global, bars_p, bars_r):
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(result_df["scenario"])
    ax.set_ylabel("People in cells with n < 5 (%)")
    ax.set_title("People at k-anonymity risk (n < 5) per scenario")
    ax.set_ylim(0, 72)
    ax.set_axisbelow(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "fig_1_people_below_five.png", dpi=150, bbox_inches="tight")
    plt.show()


    #second graphic: risk of revelation of information
    fig, ax = plt.subplots(figsize=(8,5))


    bars_global = plt.bar(x-bar_width, result_df["global_percentage_people_homogeneous"], bar_width, label="Global", color="#4C78A8")
    bars_p = plt.bar(x, result_df["minority_p_percentage_people_homogeneous"], bar_width, label="Minority P", color="#F58518")
    bars_r = plt.bar(x+bar_width, result_df["minority_r_percentage_people_homogeneous"], bar_width, label="Minority R", color="#E45756")

    for bars in (bars_global, bars_p, bars_r):
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(result_df["scenario"])
    ax.set_ylabel("People in homogeneous cells (%)")
    ax.set_title("People in cells violating l-diversity (l=2) per scenario")
    ax.set_ylim(0, 110)
    ax.set_axisbelow(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "fig_2_people_homogeneous.png", dpi=150, bbox_inches="tight")
    plt.show()

    # figure 3

    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(13,5))

    bars_empty = ax1.bar(
        x,
        result_df["grid_percentage_empty"],
        width=0.55,
        color="#6C757D"
    )

    empty_labels = [
        f"{pct:.1f}%\n({int(empty)}/{int(grid)})"
        for pct, empty, grid in zip(
            result_df["grid_percentage_empty"],
            result_df["grid_empty_cells"],
            result_df["grid_theoretical_grid"]
        )
    ]

    ax1.bar_label(bars_empty, labels=empty_labels, padding=4, fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(result_df["scenario"])
    ax1.set_ylabel("Empty cells in theoretical grid (%)")
    ax1.set_title("Empty cells")
    ax1.set_ylim(0,31)
    ax1.set_axisbelow(True)

    bar_width = 0.25

    bars_global = ax2.bar(x - bar_width, result_df["global_median"], bar_width,
                          label="Global", color="#4C78A8")
    bars_p = ax2.bar(x, result_df["minority_p_median"], bar_width,
                     label="Minority P", color="#F58518")
    bars_r = ax2.bar(x + bar_width, result_df["minority_r_median"], bar_width,
                     label="Minority R", color="#E45756")

    for bars in (bars_global, bars_p, bars_r):
        ax2.bar_label(bars, fmt="%.1f", padding=3, fontsize=8.5)

    ax2.bar_label(bars_empty, labels=empty_labels, padding=4, fontsize=9)
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(result_df["scenario"])
    ax2.set_ylabel("People median per cell (n_total)")
    ax2.set_title("Median Size per cell")
    ax2.margins(y=0.15)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Sparsity and size of cell per scenario",
        fontsize=13,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(output_dir / "fig3_sparsity_median.png", dpi=150, bbox_inches="tight")
    plt.show()

    #figure 4

    metric_columns = [
        "precision",
        "minority_r_recall",
        "minority_p_recall",
        "intermediary_recall",
        "majority_recall"
    ]

    metrics_labels = [
        "Global Precision",
        "Minority R Recall",
        "Minority P Recall",
        "Intermediary Recall",
        "Majority Recall"
    ]

    scenario_colors = {
        "A": "#D9534F",
        "B": "#2B7BB9",
        "C": "#5CB85C"
    }

    scenario_labels = {
        "A": "Scenario A",
        "B": "Scenario B",
        "C": "Scenario C"
    }

    x = np.arange(len(metric_columns))

    bar_width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    for i, (_, row) in enumerate(result_df.iterrows()):
        scenario = row["scenario"]
        values = [row[col] * 100 for col in metric_columns]

        bars = ax.bar(
            x + (i - 1) * bar_width,
            values,
            bar_width,
            label=scenario_labels.get(scenario, f"Scenario {scenario}"),
            color=scenario_colors.get(scenario),
            edgecolor="white",
            linewidth=0.6
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7.8)


    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=9.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        "Utility and coverage of allocation under the humanitarian budget",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_dir / "fig4_utilidade_cobertura.png", dpi=150, bbox_inches="tight")
    plt.show()



def build_csv(metrics_structure, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    excel_path = Path(output_dir) / "granularity_summary.xlsx"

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

        for group_name, grp_row in alloc["by_group"].items():
            prefix = str(group_name).lower().replace(" ", "_")
            for col in ["allocated", "urgent_helped", "n_high", "recall"]:
                row[f"{prefix}_{col}"] = float(grp_row[col])

        rows.append(row)

    df = pd.DataFrame(rows)
    output_path = Path(output_dir) / "granularity_summary.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")
    df.to_excel(excel_path, index=False)
    print(f"Excel stored on: {excel_path}")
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

    if cell["n_total"].sum() != len(dataset_D):
        raise ValueError("Error building cells: the total size of the dataset is wrong")

    if cell["n_high"].sum() != expected_high:
        raise ValueError("Error building cells: the total value of high necessity is wrong")

    return cell

def subsetMetrics(sub):
    sub = sub[sub["n_total"] > 0]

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
    occupied_cells = selectedCell[selectedCell["n_total"] > 0]
    metrics = {
        "global": subsetMetrics(selectedCell),
        "minority p": subsetMetrics(selectedCell[selectedCell["group"] == "Minority P"]),
        "minority r": subsetMetrics(selectedCell[selectedCell["group"] == "Minority R"]),
        "majority": subsetMetrics(selectedCell[selectedCell["group"] == "Majority"]),
        "intermediary": subsetMetrics(selectedCell[selectedCell["group"] == "Intermediary"]),
    }

    if dataset_D is not None and independent_columns is not None:
        grid_size = int(dataset_D[independent_columns].nunique().prod())
        occupied = len(occupied_cells)
        empty = grid_size - occupied    
        metrics["grid"] = {
            "theoretical_grid": grid_size,
            "occupied_cells": occupied,
            "empty_cells": empty,
            "percentage_empty": (empty / grid_size * 100) if grid_size else 0.0
        }


    return metrics


def allocation_metrics(selectedCell, scenario, budget=databaseConfigurations.HUMANITARIAN_BUDGET):
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
        raise ValueError(f"budget must be a non-negative integer, got {budget}")
    
    total_available = int(selectedCell["n_total"].sum())
    if budget > total_available:
        raise ValueError(
            f"budget ({budget}) exceeds total population ({total_available})"
        )
    
    ordered_cell = selectedCell.sort_values(
        by=["rate","n_high","n_total"] + list(scenario), ascending=[False,False, False] + [True] * len(scenario),
        na_position="last"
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
    ordered_cell["urgent_helped"] = np.where(
        ordered_cell["allocated"] == 0,
        0.0,
        ordered_cell["allocated"] * ordered_cell["rate"],
    )

    ordered_cell["false_alarms"] = ordered_cell["allocated"] - ordered_cell["urgent_helped"]

    if int(ordered_cell["allocated"].sum()) != budget:
        raise ValueError(f"Allocation mismatch: {ordered_cell['allocated'].sum()} != {budget}")

    total_helped = float(ordered_cell["urgent_helped"].sum())
    total_false_alarms = float(ordered_cell["false_alarms"].sum())

    by_group_df = ordered_cell.groupby("group")[["allocated", "urgent_helped","n_high"]].sum()
    by_group_df["recall"] = np.where(
        by_group_df["n_high"] > 0,
        by_group_df["urgent_helped"] / by_group_df["n_high"],
        0.0
    )

    by_group = {
        group: {
            "allocated": int(vals["allocated"]),
            "urgent_helped": float(vals["urgent_helped"]),
            "n_high": int(vals["n_high"]),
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


def selectCells(dataset_D,scenarioA, scenarioB, scenarioC):
    indepA = ["municipality", "group", "age_group", "gender", "shelter", "document_status"]
    indepB = ["municipality", "group", "age_group", "shelter", "document_status"]
    indepC = ["region", "group", "age_group", "gender", "shelter", "document_status"]
    cellA = build_cell_table(dataset_D,scenarioA)
    cellB = build_cell_table(dataset_D,scenarioB)
    cellC = build_cell_table(dataset_D,scenarioC)

    allocation_a, _ = allocation_metrics(cellA,scenarioA)
    allocation_b, _ = allocation_metrics(cellB,scenarioB)
    allocation_c, _ = allocation_metrics(cellC,scenarioC)


    return {
        "A": {
            "metrics": cellMetrics(cellA, dataset_D, indepA),
            "allocation": allocation_a
        },
        "B": {
            "metrics": cellMetrics(cellB, dataset_D, indepB),
            "allocation": allocation_b
        },
        "C":{
            "metrics": cellMetrics(cellC, dataset_D, indepC),
            "allocation": allocation_c
        }
    }


def diagnosticCells():

    cells_scenarioA = ["macroregion", "region", "municipality", "group", "age_group", "gender", "shelter", "document_status"]
    cells_scenarioB = ["macroregion", "region", "municipality", "group", "age_group", "shelter", "document_status"]
    cells_scenarioC = ["macroregion", "region", "group", "age_group", "gender", "shelter", "document_status"]

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        dataset_path = (
            databaseConfigurations.DATA_DIR
            / lam_folder_name(lam)
            / "dataset_d.csv"
        )
        dataset_D = commonPipeline.load_and_validate_dataset(
            dataset_path,
            size=databaseConfigurations.SAMPLE_SIZE,
            lam=lam,
            id_prefix=databaseConfigurations.ID_PREFIX_POP,
        )

        print(f"--- Diagnostic [{scenario_name} | lam={lam}] ---")
        metricsScenario = selectCells(
            dataset_D, cells_scenarioA, cells_scenarioB, cells_scenarioC
        )

        output_dir = OUTPUT_DIR / lam_folder_name(lam)
        result_df = build_csv(metricsScenario, output_dir)
        build_graphics(result_df, output_dir)


if __name__ == "__main__":
    diagnosticCells()