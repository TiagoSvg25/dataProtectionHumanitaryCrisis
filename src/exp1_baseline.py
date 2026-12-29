import pandas as pd
import databaseConfigurations
from sklearn.model_selection import StratifiedKFold
from diagnostic_granularity import build_cell_table, cellMetrics, allocation_metrics
from databaseGenerator import lam_folder_name
import commonPipeline
from pathlib import Path
import json

OUTPUT_DIR = Path("./experimentResults/FirstExperiment")
DATASET_PATH = Path("../database/dataset_D.csv")

def experimentOne(data_root=None, output_root=None):
    base_data_dir = (
        databaseConfigurations.DATA_DIR if data_root is None else Path(data_root)
    )

    base_output_dir = OUTPUT_DIR if output_root is None else Path(output_root)

    for scenario_name, lam in databaseConfigurations.LAMBDA_SCENARIOS.items():
        folder = lam_folder_name(lam)
        dataset_path = base_data_dir / folder / "dataset_d.csv"
        scenario_out_dir = base_output_dir / folder

        dataset_d = commonPipeline.load_and_validate_dataset(dataset_path,databaseConfigurations.SAMPLE_SIZE,folder, databaseConfigurations.ID_PREFIX_POP)
        baseline_cell = build_cell_table(dataset_d, databaseConfigurations.CELL_COLUMNS)

        baseline_metrics = cellMetrics(baseline_cell,dataset_d,databaseConfigurations.IND_CELL)

        baseline_allocation_metrics, baseline_ordered_cell = allocation_metrics(baseline_cell, databaseConfigurations.CELL_COLUMNS)

        scenario_out_dir.mkdir(parents=True, exist_ok=True)

        baseline_ordered_cell.to_csv(
            scenario_out_dir / "baseline_ordered_cells.csv", index=False, encoding="utf-8"
        )

        summary = {
            "scenario": scenario_name,
            "lam": float(lam),
            "cell_metrics": baseline_metrics,
            "allocation_metrics": baseline_allocation_metrics,
        }

        with (scenario_out_dir / "baseline_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(
                summary,
                f,
                indent=2,
                ensure_ascii=False,
                default=lambda x: x.item() if hasattr(x, "item") else x,
            )

        print(f"[{scenario_name} | lam={lam}]", baseline_allocation_metrics)
        print(baseline_allocation_metrics)


if __name__ == "__main__":
    experimentOne()

