"""Baseline study: can the EXISTING SemPipes operators already handle time-series data?

For each task (weather, ecg, stocks) we train the same model (HistGradientBoosting after skrub's
TableVectorizer) on the same temporal / inter-patient split with different feature sets:

  raw              only the raw columns of the current row (no history)
  manual           ~8 classic hand-written pandas features (lags, rolling stats, RR intervals)
  tsfresh          tsfresh features over a rolling window of past values (ECG: over the beat waveform)
  sempipes_generic existing sem_gen_features with a generic prompt               (needs LLM)
  sempipes_ts      existing sem_gen_features with a time-series-specific prompt  (needs LLM)

All feature transformations run *inside* the skrub pipeline, i.e. they are applied separately to the
train split and to the test split, so every method gets exactly the same history at the split boundary.

For the LLM variants we additionally check the generated code for temporal correctness:
  - future leakage: features of earlier rows must not change when later rows are removed
  - row order: the generated function must not reorder or drop rows

Usage (from the repository root):
    pixi run python -m timeseries.run_baselines                 # all tasks, LLM variants if SAIA key set
    pixi run python -m timeseries.run_baselines --tasks ecg --no-llm
    pixi run python -m timeseries.run_baselines --reuse-code    # reuse generated code, no new LLM calls
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import skrub
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, roc_auc_score, root_mean_squared_error

from timeseries.datasets import LOADERS, TSTask

RESULTS_DIR = Path(__file__).parent / "results"
CODE_DIR = RESULTS_DIR / "generated_code"
SEM_NAME = "ts_features"

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------------------------------------------------------
# Hand-written features: what a data scientist would write in ten minutes (strictly past-only)
# --------------------------------------------------------------------------------------------------


def manual_features(task_name: str):
    def weather(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        g = df.groupby("city")
        df["temp_lag1"] = g["temperature_2m_mean"].shift(1)
        df["temp_lag2"] = g["temperature_2m_mean"].shift(2)
        df["temp_diff1"] = df["temperature_2m_mean"] - df["temp_lag1"]
        df["temp_roll7"] = g["temperature_2m_mean"].transform(lambda s: s.rolling(7, min_periods=1).mean())
        df["precip_roll3"] = g["precipitation_sum"].transform(lambda s: s.rolling(3, min_periods=1).sum())
        df["pressure_diff1"] = df["pressure_msl_mean"] - g["pressure_msl_mean"].shift(1)
        doy = df["date"].dt.dayofyear
        df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        return df

    def ecg(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        g = df.groupby("record")
        df["rr_prev"] = g["r_peak_time_s"].diff()
        df["rr_prev2"] = df.groupby("record")["rr_prev"].shift(1)
        df["rr_local_mean"] = df.groupby("record")["rr_prev"].transform(lambda s: s.rolling(10, min_periods=1).mean())
        df["rr_ratio"] = df["rr_prev"] / df["rr_local_mean"]
        df["rr_expanding_median"] = df.groupby("record")["rr_prev"].transform(lambda s: s.expanding().median())
        wave = df[[f"w{i:02d}" for i in range(36)]]
        df["qrs_amplitude"] = wave.max(axis=1) - wave.min(axis=1)
        df["wave_energy"] = (wave**2).sum(axis=1)
        df["r_peak_value"] = df["w13"]
        return df

    def stocks(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        g = df.groupby("ticker")
        ret = g["close"].pct_change()
        df["ret_1d"] = ret
        df["ret_5d"] = g["close"].pct_change(5)
        df["ret_20d"] = g["close"].pct_change(20)
        df["vol_20d"] = ret.groupby(df["ticker"]).transform(lambda s: s.rolling(20, min_periods=5).std())
        df["hl_range"] = (df["high"] - df["low"]) / df["close"]
        df["volume_ratio_20d"] = df["volume"] / g["volume"].transform(lambda s: s.rolling(20, min_periods=1).mean())
        df["close_vs_ma20"] = df["close"] / g["close"].transform(lambda s: s.rolling(20, min_periods=1).mean()) - 1
        return df

    return {"weather": weather, "ecg": ecg, "stocks": stocks}[task_name]


# --------------------------------------------------------------------------------------------------
# tsfresh features
# --------------------------------------------------------------------------------------------------

ROLLING_WINDOW = {"weather": 14, "stocks": 20}
ROLLING_COLUMNS = {
    "weather": ["temperature_2m_mean", "precipitation_sum", "pressure_msl_mean", "relative_humidity_2m_mean"],
    "stocks": ["close", "volume"],
}
ECG_FC_PARAMETERS = {
    "mean": None, "standard_deviation": None, "maximum": None, "minimum": None, "median": None,
    "skewness": None, "kurtosis": None, "abs_energy": None, "absolute_sum_of_changes": None,
    "cid_ce": [{"normalize": True}], "number_peaks": [{"n": 3}],
    "autocorrelation": [{"lag": 1}, {"lag": 2}, {"lag": 3}],
    "index_mass_quantile": [{"q": 0.25}, {"q": 0.5}, {"q": 0.75}],
}


def tsfresh_features(task: TSTask):
    from tsfresh import extract_features  # pylint: disable=import-outside-toplevel
    from tsfresh.feature_extraction import MinimalFCParameters  # pylint: disable=import-outside-toplevel
    from tsfresh.utilities.dataframe_functions import roll_time_series  # pylint: disable=import-outside-toplevel

    id_col, time_col = task.id_col, task.time_col

    def rolling(df: pd.DataFrame) -> pd.DataFrame:
        """Minimal tsfresh statistics over the last W rows of each entity (window ends at the current row)."""
        cols = ROLLING_COLUMNS[task.name]
        base = df[[id_col, time_col] + cols].copy()
        base["_t"] = base.groupby(id_col).cumcount()  # integer time index per entity
        rolled = roll_time_series(
            base.drop(columns=[time_col]), column_id=id_col, column_sort="_t",
            max_timeshift=ROLLING_WINDOW[task.name] - 1, min_timeshift=0, n_jobs=0, disable_progressbar=True,
        )
        feats = extract_features(
            rolled.drop(columns=[id_col]), column_id="id", column_sort="_t",
            default_fc_parameters=MinimalFCParameters(), n_jobs=0, disable_progressbar=True,
        )
        feats.index = pd.MultiIndex.from_tuples(feats.index, names=[id_col, "_t"])
        feats = feats.drop(columns=[c for c in feats.columns if c.endswith("__length")])
        joined = base[[id_col, "_t"]].join(feats, on=[id_col, "_t"])
        out = pd.concat([df, joined.drop(columns=[id_col, "_t"]).set_index(df.index)], axis=1)
        return out

    def waveform(df: pd.DataFrame) -> pd.DataFrame:
        """tsfresh statistics over the 36-sample waveform of each beat."""
        wave_cols = [f"w{i:02d}" for i in range(36)]
        long = df[wave_cols].copy()
        long["_beat"] = np.arange(len(df))
        long = long.melt(id_vars="_beat", var_name="_pos", value_name="ecg")
        feats = extract_features(
            long, column_id="_beat", column_sort="_pos", default_fc_parameters=ECG_FC_PARAMETERS,
            n_jobs=0, disable_progressbar=True,
        ).sort_index()
        return pd.concat([df, feats.set_index(df.index)], axis=1)

    return waveform if task.name == "ecg" else rolling


# --------------------------------------------------------------------------------------------------
# SemPipes prompts
# --------------------------------------------------------------------------------------------------

GENERIC_PROMPT = "Generate additional features that are useful for the prediction task."

DOMAIN_HINTS = {
    "weather": "Weather persistence, day-to-day trends and seasonality matter for tomorrow's temperature.",
    "ecg": (
        "Derive heart-rhythm features such as RR intervals (time between consecutive R peaks of the same "
        "record) from r_peak_time_s, and beat morphology features from the waveform columns w00..w35."
    ),
    "stocks": "Use returns over several horizons, volatility, price ranges and volume dynamics.",
}


def ts_prompt(task: TSTask) -> str:
    return (
        f"The data is a time series in long format: one row per `{task.id_col}` and `{task.time_col}`, already "
        f"sorted by `{task.id_col}` and then `{task.time_col}`. Generate time-aware features such as lags, "
        f"differences, rolling-window statistics and seasonal encodings. Compute them separately per "
        f"`{task.id_col}` (groupby) and use ONLY the current and past rows: never use negative shifts, centered "
        f"windows or statistics computed over the whole column, because that leaks future information. "
        f"Do not sort, reorder, drop or deduplicate rows, and keep the original index. "
        f"{DOMAIN_HINTS[task.name]}"
    )


# --------------------------------------------------------------------------------------------------
# Pipeline + evaluation
# --------------------------------------------------------------------------------------------------


def build_pipeline(task: TSTask, variant: str):
    data = skrub.var("data").skb.mark_as_X().skb.set_description(task.description)
    y = data[task.target_col].skb.mark_as_y().skb.set_description(task.target_description)
    X = data.drop(columns=[task.target_col])

    if variant == "manual":
        X = X.skb.apply_func(manual_features(task.name))
    elif variant == "tsfresh":
        X = X.skb.apply_func(tsfresh_features(task))
    elif variant in ("sempipes_generic", "sempipes_ts"):
        prompt = GENERIC_PROMPT if variant == "sempipes_generic" else ts_prompt(task)
        X = X.sem_gen_features(nl_prompt=prompt, name=SEM_NAME, how_many=10)

    if task.name == "ecg":
        # inter-patient split: patient id and time-in-recording carry no transferable signal
        X = X.drop(columns=[task.id_col, task.time_col])

    X = X.skb.apply(skrub.TableVectorizer())
    if task.task_type == "regression":
        model = HistGradientBoostingRegressor(random_state=0)
    else:
        model = HistGradientBoostingClassifier(random_state=0, class_weight="balanced" if task.name == "ecg" else None)
    return X.skb.apply(model, y=y)


def score(task: TSTask, y_true, y_pred, y_proba=None) -> dict:
    if task.task_type == "regression":
        return {"RMSE": root_mean_squared_error(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred)}
    out = {"F1": f1_score(y_true, y_pred), "BalAcc": balanced_accuracy_score(y_true, y_pred)}
    if y_proba is not None:
        out["AUC"] = roc_auc_score(y_true, y_proba)
    return out


def check_temporal_correctness(task: TSTask, code: str, train: pd.DataFrame) -> dict:
    """Run the generated function on a full and a truncated history and compare the shared rows."""
    from sempipes.code_generation.safe_exec import safe_exec  # pylint: disable=import-outside-toplevel

    func = safe_exec(code, variable_to_return="_sem_gen_features")
    X = train.drop(columns=[task.target_col]).reset_index(drop=True)
    cutoff = X[task.time_col].quantile(0.7)
    early_mask = (X[task.time_col] <= cutoff).to_numpy()
    full = func(X.copy(deep=True)).reset_index(drop=True)
    early = func(X[early_mask].copy(deep=True)).reset_index(drop=True)
    new_cols = [c for c in full.columns if c not in X.columns]

    # compare by POSITION, not index label: generated code may legitimately renumber the index
    order_ok = len(full) == len(X) and full[list(X.columns)].equals(X)
    full_early = full[early_mask].reset_index(drop=True)
    leaking = []
    for col in new_cols:
        a, b = full_early[col], early[col]
        try:
            same = np.allclose(pd.to_numeric(a), pd.to_numeric(b), equal_nan=True, rtol=1e-6, atol=1e-9)
        except (TypeError, ValueError):
            same = a.astype(str).equals(b.astype(str))
        if not same:
            leaking.append(col)
    return {"n_new_features": len(new_cols), "row_order_preserved": order_ok,
            "leaking_features": leaking, "leakage_rate": len(leaking) / max(len(new_cols), 1)}


def run_variant(task: TSTask, variant: str, reuse_code: bool, repeat: int = 0) -> dict:
    train, test = task.train_test()
    predictions = build_pipeline(task, variant)
    learner = predictions.skb.make_learner(fitted=False, keep_subsampling=False)

    env_train, env_test = predictions.skb.get_data(), predictions.skb.get_data()  # defaults of sempipes vars
    env_train["data"], env_test["data"] = train, test
    suffix = f"__r{repeat}" if repeat else ""
    code_path = CODE_DIR / f"{task.name}__{variant}{suffix}.py"
    if variant.startswith("sempipes"):
        from sempipes.inspection.pipeline_summary import summarise_pipeline  # pylint: disable=import-outside-toplevel

        summary = summarise_pipeline(predictions, None)
        env_train[f"sempipes_pipeline_summary__{SEM_NAME}"] = summary
        if reuse_code and code_path.exists():
            state = {"generated_code": code_path.read_text(encoding="utf-8")}
            env_train[f"sempipes_prefitted_state__{SEM_NAME}"] = state
            env_test[f"sempipes_prefitted_state__{SEM_NAME}"] = state

    start = time.time()
    learner.fit(env_train)
    fit_seconds = time.time() - start
    y_pred = learner.predict(env_test)
    y_proba = None
    if task.task_type == "classification":
        y_proba = learner.predict_proba(env_test)[:, 1]

    result = {"task": task.name, "variant": variant, "repeat": repeat, **score(task, test[task.target_col], y_pred, y_proba),
              "fit_seconds": round(fit_seconds, 1)}

    if variant.startswith("sempipes"):
        code = learner.find_fitted_estimator(SEM_NAME).generated_code_
        CODE_DIR.mkdir(parents=True, exist_ok=True)
        code_path.write_text(code, encoding="utf-8")
        try:
            result.update(check_temporal_correctness(task, code, train))
        except Exception as err:  # pylint: disable=broad-except
            result["temporal_check_error"] = f"{type(err).__name__}: {err}"
    return result


def configure_llm() -> bool:
    if not (os.environ.get("SAIA_API_KEY") and os.environ.get("SAIA_API_BASE")):
        from dotenv import load_dotenv  # pylint: disable=import-outside-toplevel

        load_dotenv()
    if not (os.environ.get("SAIA_API_KEY") and os.environ.get("SAIA_API_BASE")):
        return False
    from saia_setup import configure_saia  # pylint: disable=import-outside-toplevel

    configure_saia()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    parser.add_argument("--variants", nargs="+",
                        default=["raw", "manual", "tsfresh", "sempipes_generic", "sempipes_ts"])
    parser.add_argument("--no-llm", action="store_true", help="skip the SemPipes variants")
    parser.add_argument("--reuse-code", action="store_true", help="reuse previously generated code (no LLM calls)")
    parser.add_argument("--repeat-ids", nargs="+", type=int, default=[0],
                        help="repeat the LLM variants, e.g. --repeat-ids 1 2 (0 = the first run)")
    args = parser.parse_args()

    variants = [v for v in args.variants if not (args.no_llm and v.startswith("sempipes"))]
    if any(v.startswith("sempipes") for v in variants) and not args.reuse_code and not configure_llm():
        print("SAIA_API_KEY / SAIA_API_BASE not set (see timeseries/README.md) -> skipping SemPipes variants.\n")
        variants = [v for v in variants if not v.startswith("sempipes")]
    elif args.reuse_code:
        import sempipes  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for task_name in args.tasks:
        task = LOADERS[task_name]()
        runs = [(v, r) for v in variants for r in (args.repeat_ids if v.startswith("sempipes") else [0])]
        for variant, repeat in runs:
            print(f"--> {task_name:8s} {variant} repeat={repeat} ...", flush=True)
            try:
                res = run_variant(task, variant, args.reuse_code, repeat)
            except Exception as err:  # pylint: disable=broad-except
                res = {"task": task_name, "variant": variant, "repeat": repeat, "error": f"{type(err).__name__}: {err}"}
            print("    " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                                       if k not in ("task", "variant")}), flush=True)
            results.append(res)

    table = pd.DataFrame(results)
    out = RESULTS_DIR / "baselines.csv"
    if out.exists():  # keep results of tasks/variants that were not re-run
        old = pd.read_csv(out)
        old["repeat"] = old.get("repeat", pd.Series(0, index=old.index)).fillna(0).astype(int)
        key = ["task", "variant", "repeat"]
        keep = ~old.set_index(key).index.isin(table.set_index(key).index)
        table = pd.concat([old[keep], table], ignore_index=True)
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print("\n", table.drop(columns=[c for c in ("leaking_features",) if c in table]).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
