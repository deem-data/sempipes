"""Can the SemPipes optimizer close the gap to hand-written time-series features?

Runs SemPipes' operator optimizer (COLOPRO with Monte Carlo tree search) on the time-series-prompted
`sem_gen_features` pipeline. The optimizer only sees the TRAINING split and scores candidate code with
cross-validation; for ECG the folds are grouped by patient, so validation is always on unseen patients.
Afterwards every candidate is re-fitted on the full training split and scored once on the held-out test
split, and checked for future leakage.

    pixi run python -m timeseries.optimise --task ecg --trials 10
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

from timeseries.datasets import LOADERS
from timeseries.run_baselines import (
    CODE_DIR, RESULTS_DIR, SEM_NAME, build_pipeline, check_temporal_correctness, configure_llm, score,
)

SCORING = {"ecg": "roc_auc", "stocks": "roc_auc", "weather": "neg_root_mean_squared_error"}


def cv_splits(task, train: pd.DataFrame, n_splits: int = 5):
    if task.name == "ecg":  # validate on unseen patients, like the real test split
        return list(GroupKFold(n_splits=n_splits).split(train, groups=train[task.id_col]))
    # forward-chaining over calendar time: always validate on a later period than we train on
    dates = train[task.time_col]
    order = dates.rank(method="dense").astype(int).to_numpy()
    unique_days = sorted(set(order))
    splits = []
    for tr_days, va_days in TimeSeriesSplit(n_splits=n_splits).split(unique_days):
        tr_set, va_set = {unique_days[i] for i in tr_days}, {unique_days[i] for i in va_days}
        splits.append(([i for i, d in enumerate(order) if d in tr_set], [i for i, d in enumerate(order) if d in va_set]))
    return splits


def evaluate_on_test(task, code: str, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    predictions = build_pipeline(task, "sempipes_ts")
    learner = predictions.skb.make_learner(fitted=False, keep_subsampling=False)
    state = {"generated_code": code}
    env_train, env_test = predictions.skb.get_data(), predictions.skb.get_data()
    env_train.update({"data": train, f"sempipes_prefitted_state__{SEM_NAME}": state})
    env_test.update({"data": test, f"sempipes_prefitted_state__{SEM_NAME}": state})
    learner.fit(env_train)
    y_pred = learner.predict(env_test)
    y_proba = learner.predict_proba(env_test)[:, 1] if task.task_type == "classification" else None
    return score(task, test[task.target_col], y_pred, y_proba)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="ecg", choices=list(LOADERS))
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()

    if not configure_llm():
        raise SystemExit("SAIA key missing, see timeseries/README.md")
    import sempipes  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    from sempipes.optimisers import MonteCarloTreeSearch, optimise_colopro  # pylint: disable=import-outside-toplevel

    task = LOADERS[args.task]()
    train, test = task.train_test()
    predictions = build_pipeline(task, "sempipes_ts")

    start = time.time()
    outcomes = optimise_colopro(
        predictions,
        num_trials=args.trials,
        scoring=SCORING[task.name],
        search=MonteCarloTreeSearch(),
        cv=cv_splits(task, train),
        num_hpo_iterations_per_trial=1,
        additional_env_variables={"data": train},
        run_name=f"timeseries_{task.name}",
    )
    minutes = (time.time() - start) / 60

    rows = []
    out_dir = CODE_DIR / f"optimise_{task.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, outcome in enumerate(outcomes):
        code = outcome.states.get(SEM_NAME)["generated_code"]
        (out_dir / f"trial_{i:02d}.py").write_text(code, encoding="utf-8")
        row = {"trial": i, "cv_score": round(outcome.score, 4)}
        row.update({f"test_{k}": round(v, 4) for k, v in evaluate_on_test(task, code, train, test).items()})
        if i > 0:  # trial 0 is the empty starting point without features
            check = check_temporal_correctness(task, code, train)
            row.update(n_features=check["n_new_features"], leakage_rate=check["leakage_rate"],
                       row_order_ok=check["row_order_preserved"])
        rows.append(row)
        print(row, flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"optimise_{task.name}.csv", index=False)
    best = table.iloc[1:]["cv_score"].idxmax()
    print(f"\nOptimisation took {minutes:.1f} min for {args.trials} trials")
    print(table.to_string(index=False))
    print(f"\nBest by CV (what you would pick without peeking at test): trial {best} -> "
          f"{table.loc[best].filter(like='test_').to_dict()}")


if __name__ == "__main__":
    main()
