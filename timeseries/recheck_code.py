"""Re-run the temporal-correctness check on all saved generated code and update baselines.csv (no LLM calls).

    pixi run python -m timeseries.recheck_code
"""

import pandas as pd

from timeseries.datasets import LOADERS
from timeseries.run_baselines import CODE_DIR, RESULTS_DIR, check_temporal_correctness

table = pd.read_csv(RESULTS_DIR / "baselines.csv")
table["repeat"] = table["repeat"].fillna(0).astype(int)
tasks = {}
ok = table["variant"].str.startswith("sempipes") & table["error"].isna()
for i, row in table[ok].iterrows():
    suffix = f"__r{row['repeat']}" if row["repeat"] else ""
    path = CODE_DIR / f"{row['task']}__{row['variant']}{suffix}.py"
    task = tasks.setdefault(row["task"], LOADERS[row["task"]]())
    check = check_temporal_correctness(task, path.read_text(encoding="utf-8"), task.train_test()[0])
    table.loc[i, "row_order_preserved"] = check["row_order_preserved"]
    table.loc[i, "leaking_features"] = str(check["leaking_features"])
    table.loc[i, "leakage_rate"] = check["leakage_rate"]
    print(f"{row['task']:8s} {row['variant']:17s} r{row['repeat']}  leak={check['leakage_rate']:.1f} "
          f"order_ok={check['row_order_preserved']} {check['leaking_features']}")
table.to_csv(RESULTS_DIR / "baselines.csv", index=False)
