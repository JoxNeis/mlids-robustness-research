"""Evaluation report built from `prediction-cm/` and `predictions/`.

Builds two DataFrames:

* class metrics: one row per run x model x scenario x population x class
* model metrics: one row per run x model x scenario x population, with the same
  metric columns as `evaluation-metric.csv`, plus robustness columns from the predictions

A population is `all` (every test row), `noisy` (only the rows the noise touched) or
`intact` (only the untouched rows). The confusion-matrix files only give `all` (the old
runs also give `noisy`). The predictions give all three, as well as flip rate,
confidence and the clean-prediction baseline for each row.

Usage (from the repo root, with the rapids env):
    python prediction_report.py                # build report/*.csv
    python prediction_report.py --force        # also re-count every predictions file
    python prediction_report.py --notebook     # also write prediction-report.ipynb
    python prediction_report.py --notebook --execute --runs all
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
CM_ROOT = ROOT / "prediction-cm"
PREDICTIONS_ROOT = ROOT / "predictions"
CACHE_ROOT = ROOT / "cache"
REPORT_ROOT = ROOT / "report"
NOTEBOOK_PATH = ROOT / "prediction-report.ipynb"

MODEL_METRICS_FILE = REPORT_ROOT / "model-metrics.csv"
CLASS_METRICS_FILE = REPORT_ROOT / "class-metrics.csv"
OUTCOMES_FILE = REPORT_ROOT / "outcome-counts.parquet"  # cache of the counted predictions

BENIGN = "Benign"
CLEAN = "clean"
CONFIDENT_THRESHOLD = 0.9
PROBABILITY_FLOOR = 1e-7
POPULATIONS = ["all", "noisy", "intact"]
NOISE_ORDER = ["clean", "gaussian", "missing", "multiplicative", "uniform"]
MODEL_NAMES = {"knn": "KNN", "svm": "SVM", "rf": "Random Forest", "xgb": "XGBoost", "logreg": "Logistic Regression"}
KEYS = ["run", "model", "scenario", "noise_type", "intensity", "population"]

# metrics where a lower value is better (used for highlighting and "best model" picks)
LOWER_IS_BETTER = {
    "Error rate", "False alarm rate (benign FPR)", "Missed attack rate (FNR)", "Flip rate", "Broken rate",
    "Evasion rate", "Induced false alarm rate", "Confident error share", "Log loss", "FP", "FN", "FPR", "FNR",
    "benign_rate", "flip_rate", "f1_drop", "most_confused_share",
}
# metrics that also get a clean baseline, a drop (clean - noisy) and a retention (noisy / clean)
DROP_METRICS = ["Accuracy", "Macro f1", "Weighted f1", "MCC", "Detection rate (attack recall)"]


# --------------------------------------------------------------------------------------
# Metrics from one confusion matrix (same conventions as prediction-cm-metrics.ipynb)
# --------------------------------------------------------------------------------------
def safe_div(a, b):
    """a / b, but 0 where b == 0 (sklearn's zero_division=0)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out = np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)
    return out if out.ndim else float(out)


def evaluate(cm: pd.DataFrame, benign: str = BENIGN) -> tuple[pd.DataFrame, dict]:
    """Per-class DataFrame and overall metrics dict for one confusion matrix (rows = true)."""
    C = cm.to_numpy().astype(np.int64)
    N = int(C.sum())
    t, p, tp = C.sum(axis=1), C.sum(axis=0), np.diag(C)
    fp, fn = p - tp, t - tp
    tn = N - tp - fp - fn

    pc = pd.DataFrame({
        "support": t, "predicted": p, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "specificity": safe_div(tn, tn + fp),
        "FPR": safe_div(fp, fp + tn),
        "FNR": safe_div(fn, fn + tp),
        "NPV": safe_div(tn, tn + fn),
        "jaccard": safe_div(tp, tp + fp + fn),
    }, index=pd.Index(cm.index, name="class"))
    pc = pc[(pc.support > 0) | (pc.FP > 0)]  # drop classes with no samples and no predictions

    m = {"N": N, "classes": len(pc)}
    correct = int(tp.sum())
    acc = safe_div(correct, N)
    m["Accuracy"] = acc
    m["Error rate"] = 1 - acc if N else 0.0
    m["Balanced accuracy"] = pc.loc[pc.support > 0, "recall"].mean()
    for k in ["precision", "recall", "f1"]:
        m[f"Macro {k}"] = pc[k].mean()
    for k in ["precision", "recall", "f1"]:
        m[f"Weighted {k}"] = safe_div((pc.support * pc[k]).sum(), N)
    TP, FP, FN = int(pc.TP.sum()), int(pc.FP.sum()), int(pc.FN.sum())
    m["Micro precision"] = safe_div(TP, TP + FP)
    m["Micro recall"] = safe_div(TP, TP + FN)
    m["Micro f1"] = safe_div(2 * TP, 2 * TP + FP + FN)
    tsum = float((t * p).sum())
    pe = safe_div(tsum, float(N) ** 2)
    m["Cohen's kappa"] = safe_div(acc - pe, 1 - pe)
    den = np.sqrt((float(N) ** 2 - float((p ** 2).sum())) * (float(N) ** 2 - float((t ** 2).sum())))
    m["MCC"] = safe_div(correct * float(N) - tsum, den)

    if benign in cm.index:
        b = cm.index.get_loc(benign)
        TNb = int(C[b, b])
        FPb = int(t[b] - C[b, b])  # benign -> some attack (false alarm)
        FNb = int(p[b] - C[b, b])  # attack -> benign (missed attack)
        TPb = N - TNb - FPb - FNb  # attack -> any attack class
        m["Detection rate (attack recall)"] = safe_div(TPb, TPb + FNb)
        m["False alarm rate (benign FPR)"] = safe_div(FPb, FPb + TNb)
        m["Missed attack rate (FNR)"] = safe_div(FNb, TPb + FNb)
        m["Attack precision"] = safe_div(TPb, TPb + FPb)
        m["Attack f1"] = safe_div(2 * TPb, 2 * TPb + FPb + FNb)
        m["Binary accuracy"] = safe_div(TPb + TNb, N)
    return pc, m


# --------------------------------------------------------------------------------------
# Scenario names
# --------------------------------------------------------------------------------------
def parse_scenario(scenario: str) -> tuple[str, float]:
    if scenario == CLEAN:
        return CLEAN, 0.0
    noise_type, intensity = scenario.rsplit("-", 1)
    return noise_type, int(intensity) / 100


def scenario_sort_key(scenario: str):
    noise_type, intensity = parse_scenario(scenario)
    order = NOISE_ORDER.index(noise_type) if noise_type in NOISE_ORDER else len(NOISE_ORDER)
    return order, noise_type, intensity


def describe_scenario(scenario: str) -> str:
    noise_type, intensity = parse_scenario(scenario)
    if noise_type == CLEAN:
        return "Clean test set (no noise)"
    return f"{noise_type.capitalize()} noise on {intensity:.0%} of the test rows"


def sort_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(_s=df["scenario"].map(lambda s: scenario_sort_key(s)),
                   _p=df["population"].map(POPULATIONS.index))
    by = ["run", "model", "_s", "_p"] + (["_c"] if "_c" in df else [])
    return df.sort_values(by, kind="stable").drop(columns=["_s", "_p", "_c"], errors="ignore").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Reading prediction-cm/
# --------------------------------------------------------------------------------------
def load_cm_file(path: Path) -> pd.DataFrame | None:
    df = pd.read_csv(path)
    if "true_class" not in df.columns:
        return None
    cm = df.iloc[:, df.columns.get_loc("true_class"):].set_index("true_class")
    labels = list(cm.index) + [c for c in cm.columns if c not in cm.index]
    return cm.reindex(index=labels, columns=labels, fill_value=0).astype("int64").rename_axis(None)


def iter_cm_files(runs=None):
    """Yield (run, model, scenario, population, path). Old files are named
    `<scenario>-<all|noisy>-confusion-matrix.csv`, new ones `<scenario>.csv` (population all)."""
    for path in sorted(CM_ROOT.glob("*/*/*.csv")):
        run, model = path.parts[-3], path.parts[-2]
        if runs is not None and run not in runs:
            continue
        stem = path.stem.removesuffix("-confusion-matrix")
        population = "all"
        for pop in ("all", "noisy", "intact"):
            if stem.endswith(f"-{pop}"):
                stem, population = stem[: -len(pop) - 1], pop
        yield run, model, stem, population, path


# --------------------------------------------------------------------------------------
# Reading predictions/: count every (is_noise, label, prediction, clean_prediction) outcome
# --------------------------------------------------------------------------------------
def predictions_path(run, model, scenario) -> Path:
    return PREDICTIONS_ROOT / run / f"model={model}" / f"scenario={scenario}" / "predictions.parquet"


def iter_prediction_files(runs=None):
    for path in sorted(PREDICTIONS_ROOT.glob("*/model=*/scenario=*/predictions.parquet")):
        run = path.parts[-4]
        model = path.parts[-3].removeprefix("model=")
        scenario = path.parts[-2].removeprefix("scenario=")
        if runs is None or run in runs:
            yield run, model, scenario, path


def load_classes(run: str) -> list[str] | None:
    path = CACHE_ROOT / run / "classes.json"
    return json.loads(path.read_text()) if path.exists() else None


def _column(table, name):
    if name not in table.column_names:
        return None
    return table[name].to_numpy().astype(np.float64)  # nulls become NaN


def count_outcomes(path: Path, n_classes: int) -> pd.DataFrame:
    """One row per distinct (is_noise, label, prediction, clean_prediction), with row counts
    and the sums needed for the confidence metrics. Small, so the rest works on this table."""
    table = pq.read_table(path)
    y = table["label"].to_numpy().astype(np.int64)
    p = table["prediction"].to_numpy().astype(np.int64)
    c = table["clean_prediction"].to_numpy().astype(np.int64)
    z = table["is_noise"].to_numpy().astype(np.int64)
    K = n_classes
    idx = ((z * K + y) * K + p) * K + c
    size = 2 * K ** 3

    def sums(values):
        if values is None:
            return np.full(size, np.nan)
        ok = ~np.isnan(values)
        return np.bincount(idx[ok], weights=values[ok], minlength=size)

    conf = _column(table, "confidence")
    tcp = _column(table, "true_class_probability")
    disp = _column(table, "displacement")
    rows = np.bincount(idx, minlength=size)
    has_conf = conf is not None and not np.isnan(conf).all()
    out = {
        "rows": rows,
        "confidence_rows": sums(np.where(np.isnan(conf), np.nan, 1.0)) if has_conf else np.zeros(size),
        "confidence_sum": sums(conf) if has_conf else np.zeros(size),
        # compared in float32 like the stored confidence, so 0.9 counts as confident
        "confident_rows": sums(np.where(np.isnan(conf), np.nan,
                                        (conf.astype(np.float32) >= np.float32(CONFIDENT_THRESHOLD)).astype(float)))
        if has_conf else np.zeros(size),
        "log_loss_sum": sums(-np.log(np.clip(tcp, PROBABILITY_FLOOR, None))) if tcp is not None else np.zeros(size),
        "log_loss_rows": sums(np.where(np.isnan(tcp), np.nan, 1.0)) if tcp is not None else np.zeros(size),
        "displacement_sum": sums(disp) if disp is not None else np.zeros(size),
    }
    keep = rows > 0
    cells = np.nonzero(keep)[0]
    df = pd.DataFrame({
        "is_noise": (cells // K ** 3).astype(bool),
        "label": (cells // K ** 2) % K,
        "prediction": (cells // K) % K,
        "clean_prediction": cells % K,
        **{k: v[keep] for k, v in out.items()},
    })
    return df


def count_every_prediction(runs=None, force=False, verbose=True) -> pd.DataFrame:
    """Outcome counts for every predictions file, cached in report/outcome-counts.parquet.
    A file is re-counted when its size or modification time changes, or with force=True."""
    cached = pd.read_parquet(OUTCOMES_FILE) if OUTCOMES_FILE.exists() and not force else pd.DataFrame()
    stamps = {}
    if not cached.empty:
        stamps = cached.groupby(["run", "model", "scenario"])["source_stamp"].first().to_dict()

    files = list(iter_prediction_files(runs))
    tables, started, recounted = [], time.time(), 0
    for i, (run, model, scenario, path) in enumerate(files, 1):
        stat = path.stat()
        stamp = f"{stat.st_size}:{stat.st_mtime_ns}"
        key = (run, model, scenario)
        if stamps.get(key) == stamp:
            tables.append(cached[(cached.run == run) & (cached.model == model) & (cached.scenario == scenario)])
            continue
        classes = load_classes(run)
        if classes is None:
            raise FileNotFoundError(f"{CACHE_ROOT / run / 'classes.json'} is needed to decode {path}")
        t = count_outcomes(path, len(classes))
        t.insert(0, "source_stamp", stamp)
        t.insert(0, "scenario", scenario)
        t.insert(0, "model", model)
        t.insert(0, "run", run)
        tables.append(t)
        recounted += 1
        if verbose:
            print(f"\r[{i}/{len(files)}] counted {run}/{model}/{scenario}  ({time.time() - started:.0f}s)",
                  end="", flush=True)
    if verbose and recounted:
        print()
    outcomes = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if recounted or force:
        keep = cached
        if not cached.empty and runs is not None:
            keep = cached[~cached.run.isin(runs)]  # keep the cache of runs we did not look at
        else:
            keep = pd.DataFrame()
        REPORT_ROOT.mkdir(exist_ok=True)
        pd.concat([keep, outcomes], ignore_index=True).to_parquet(OUTCOMES_FILE, index=False)
    return outcomes


# --------------------------------------------------------------------------------------
# Scoring one population of one predictions file
# --------------------------------------------------------------------------------------
def matrix(o: pd.DataFrame, column: str, classes: list[str]) -> pd.DataFrame:
    K = len(classes)
    C = np.zeros((K, K), dtype=np.int64)
    np.add.at(C, (o["label"].to_numpy(), o[column].to_numpy()), o["rows"].to_numpy())
    return pd.DataFrame(C, index=classes, columns=classes)


def _mean(sums, rows):
    rows = float(np.sum(rows))
    return float(np.sum(sums)) / rows if rows else np.nan


def score_outcomes(o: pd.DataFrame, classes: list[str]):
    """(class table, model metrics) for one population, including the clean baseline."""
    cm = matrix(o, "prediction", classes)
    clean_cm = matrix(o, "clean_prediction", classes)
    pc, m = evaluate(cm)
    clean_pc, clean_m = evaluate(clean_cm)

    y, p, c, rows = (o[k].to_numpy() for k in ("label", "prediction", "clean_prediction", "rows"))
    b = classes.index(BENIGN) if BENIGN in classes else -1
    attack = y != b
    error = y != p
    flipped = p != c

    m["Flip rate"] = _mean(rows * flipped, rows)
    m["Broken rate"] = _mean(rows * ((c == y) & (p != y)), rows)  # right on clean, wrong now
    m["Fixed rate"] = _mean(rows * ((c != y) & (p == y)), rows)   # wrong on clean, right now
    sel = attack & (c != b)
    m["Evasion rate"] = _mean(rows[sel] * (p[sel] == b), rows[sel])  # detected attacks that now look benign
    sel = ~attack & (c == b)
    m["Induced false alarm rate"] = _mean(rows[sel] * (p[sel] != b), rows[sel])
    m["Mean confidence"] = _mean(o["confidence_sum"], o["confidence_rows"])
    m["Mean error confidence"] = _mean(o["confidence_sum"][error], o["confidence_rows"][error])
    m["Confident error share"] = _mean(o["confident_rows"][error], o["confidence_rows"][error])
    m["Log loss"] = _mean(o["log_loss_sum"], o["log_loss_rows"])
    m["Mean displacement"] = _mean(o["displacement_sum"], rows)
    if not o["confidence_rows"].sum():
        for k in ["Mean confidence", "Mean error confidence", "Confident error share"]:
            m[k] = np.nan
    if not o["log_loss_rows"].sum():
        m["Log loss"] = np.nan
    for k in DROP_METRICS:
        m[f"Clean {k}"] = clean_m.get(k, np.nan)

    # per-class extras, by true class
    by_class = pd.DataFrame({"label": y, "rows": rows, "flipped": rows * flipped,
                             "conf_sum": o["confidence_sum"], "conf_rows": o["confidence_rows"]})
    g = by_class.groupby("label")[["rows", "flipped", "conf_sum", "conf_rows"]].sum()
    g.index = [classes[i] for i in g.index]
    g = g.reindex(pc.index)
    pc["flip_rate"] = safe_div(g["flipped"].fillna(0), g["rows"].fillna(0))
    pc["mean_confidence"] = (g["conf_sum"] / g["conf_rows"].replace(0, np.nan)).to_numpy()
    pc = add_class_confusions(pc, cm)
    clean_pc = add_class_confusions(clean_pc, clean_cm)
    for k in ["precision", "recall", "f1", "benign_rate"]:
        pc[f"clean_{k}"] = clean_pc[k].reindex(pc.index)
    return pc, m


def add_class_confusions(pc: pd.DataFrame, cm: pd.DataFrame) -> pd.DataFrame:
    """benign_rate (share of the class predicted Benign) and the class it is most often mistaken for."""
    pc = pc.copy()
    C = cm.reindex(index=pc.index).to_numpy()
    support = C.sum(axis=1)
    pc["benign_rate"] = safe_div(C[:, cm.columns.get_loc(BENIGN)], support) if BENIGN in cm.columns else np.nan
    off = C.copy()
    for i, name in enumerate(pc.index):
        off[i, cm.columns.get_loc(name)] = 0
    j = off.argmax(axis=1)
    top = off[np.arange(len(j)), j]
    pc["most_confused_as"] = np.where(top > 0, cm.columns.to_numpy()[j], "")
    pc["most_confused_share"] = safe_div(top, support)
    return pc


# --------------------------------------------------------------------------------------
# Building the two report tables
# --------------------------------------------------------------------------------------
def _records(run, model, scenario, population, pc, m, source):
    noise_type, intensity = parse_scenario(scenario)
    keys = dict(run=run, model=model, scenario=scenario, noise_type=noise_type,
                intensity=intensity, population=population)
    model_row = {**keys, **m, "source": source}
    class_rows = pc.reset_index().assign(**keys, _c=range(len(pc)))
    return model_row, class_rows


def build_report(runs=None, force=False, verbose=True, save=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (model_metrics, class_metrics) for every run, model, scenario and population."""
    model_rows, class_tables, checks = [], [], []

    # 1) predictions: all, noisy and intact populations with the robustness extras
    outcomes = count_every_prediction(runs, force=force, verbose=verbose)
    from_predictions = set()
    if not outcomes.empty:
        for (run, model, scenario), o in outcomes.groupby(["run", "model", "scenario"], sort=False):
            classes = load_classes(run)
            for population in POPULATIONS:
                sub = {"all": o, "noisy": o[o.is_noise], "intact": o[~o.is_noise]}[population]
                if sub.empty or (population == "intact" and not o.is_noise.any()):
                    continue  # clean scenario: intact == all, noisy is empty
                pc, m = score_outcomes(sub, classes)
                mr, cr = _records(run, model, scenario, population, pc, m, "predictions")
                model_rows.append(mr)
                class_tables.append(cr)
                from_predictions.add((run, model, scenario, population))
                if population == "all":
                    checks.append((run, model, scenario, matrix(sub, "prediction", classes)))

    # 2) confusion-matrix files: everything the predictions did not cover (the old runs),
    #    and a check that the predictions give the same matrix as the saved file
    mismatches = []
    cm_paths = {}
    for run, model, scenario, population, path in iter_cm_files(runs):
        cm_paths[(run, model, scenario, population)] = path
        if (run, model, scenario, population) in from_predictions:
            continue
        cm = load_cm_file(path)
        if cm is None:
            continue
        pc, m = evaluate(cm)
        mr, cr = _records(run, model, scenario, population, pc, m, "prediction-cm")
        model_rows.append(mr)
        class_tables.append(cr)
    for run, model, scenario, cm in checks:
        path = cm_paths.get((run, model, scenario, "all"))
        if path is None:
            continue
        saved = load_cm_file(path)
        if saved is None or not saved.reindex_like(cm).fillna(-1).astype(np.int64).equals(cm):
            mismatches.append(str(path.relative_to(ROOT)))
    if mismatches:
        warnings.warn(f"{len(mismatches)} confusion matrices differ from their predictions: {mismatches[:5]}")
    elif verbose and checks:
        print(f"Checked {len(checks)} prediction-cm files against the predictions: all identical")

    model_metrics = sort_table(pd.DataFrame(model_rows))
    class_metrics = sort_table(pd.concat(class_tables, ignore_index=True))
    model_metrics, class_metrics = fill_clean_baseline(model_metrics, class_metrics)

    front = KEYS + ["class"]
    class_metrics = class_metrics[front + [c for c in class_metrics.columns if c not in front]]
    if save:
        REPORT_ROOT.mkdir(exist_ok=True)
        model_metrics.to_csv(MODEL_METRICS_FILE, index=False)
        class_metrics.to_csv(CLASS_METRICS_FILE, index=False)
        if verbose:
            print(f"Saved {MODEL_METRICS_FILE.relative_to(ROOT)} ({len(model_metrics)} rows) and "
                  f"{CLASS_METRICS_FILE.relative_to(ROOT)} ({len(class_metrics)} rows)")
    return model_metrics, class_metrics


def fill_clean_baseline(model_metrics, class_metrics):
    """Drop and retention columns. Rows from predictions compare against the clean prediction of
    the same rows. Rows from confusion-matrix files only have the clean scenario to compare with,
    so only their `all` population gets a baseline."""
    mm, cm = model_metrics.copy(), class_metrics.copy()
    for k in DROP_METRICS:
        if f"Clean {k}" not in mm:
            mm[f"Clean {k}"] = np.nan
    for k in ["precision", "recall", "f1", "benign_rate"]:
        if f"clean_{k}" not in cm:
            cm[f"clean_{k}"] = np.nan

    clean_all = mm[(mm.scenario == CLEAN) & (mm.population == "all")].set_index(["run", "model"])
    miss = mm["source"].eq("prediction-cm") & mm.population.eq("all")
    for k in DROP_METRICS:
        base = pd.Series(list(zip(mm.run, mm.model)), index=mm.index).map(clean_all[k])
        mm.loc[miss, f"Clean {k}"] = base[miss]
        mm[f"{k} drop"] = mm[f"Clean {k}"] - mm[k]
        mm[f"{k} retention"] = mm[k] / mm[f"Clean {k}"].replace(0, np.nan)

    clean_cls = cm[(cm.scenario == CLEAN) & (cm.population == "all")].set_index(["run", "model", "class"])
    src = cm[["run", "model", "scenario", "population"]].merge(
        mm[["run", "model", "scenario", "population", "source"]], how="left")["source"]
    miss = (src.eq("prediction-cm") & cm.population.eq("all")).to_numpy()
    idx = pd.MultiIndex.from_frame(cm[["run", "model", "class"]])
    for k in ["precision", "recall", "f1", "benign_rate"]:
        base = clean_cls[k].reindex(idx).to_numpy()
        cm.loc[miss, f"clean_{k}"] = base[miss]
    cm["f1_drop"] = cm["clean_f1"] - cm["f1"]
    cm["recall_drop"] = cm["clean_recall"] - cm["recall"]
    return mm, cm


def load_report(runs=None, rebuild=False, verbose=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read report/*.csv, building them first if they are missing (or rebuild=True)."""
    if rebuild or not (MODEL_METRICS_FILE.exists() and CLASS_METRICS_FILE.exists()):
        return build_report(runs, verbose=verbose)
    mm = pd.read_csv(MODEL_METRICS_FILE)
    cm = pd.read_csv(CLASS_METRICS_FILE, keep_default_na=False, na_values=[""])
    cm["most_confused_as"] = cm["most_confused_as"].fillna("")
    if runs is not None:
        mm, cm = mm[mm.run.isin(runs)], cm[cm.run.isin(runs)]
    return mm, cm


# --------------------------------------------------------------------------------------
# Notebook report
# --------------------------------------------------------------------------------------
SUMMARY_COLUMNS = [
    "Accuracy", "Balanced accuracy", "Macro precision", "Macro recall", "Macro f1", "Weighted f1", "MCC",
    "Cohen's kappa", "Detection rate (attack recall)", "False alarm rate (benign FPR)", "Attack f1",
]
NOISY_COLUMNS = [
    "N", "Accuracy", "Macro f1", "Macro f1 drop", "Macro f1 retention", "MCC",
    "Detection rate (attack recall)", "Detection rate (attack recall) drop", "False alarm rate (benign FPR)",
    "Flip rate", "Broken rate", "Evasion rate", "Mean confidence", "Confident error share",
]
SHORT = {
    "Detection rate (attack recall)": "Detection rate",
    "Detection rate (attack recall) drop": "Detection drop",
    "False alarm rate (benign FPR)": "False alarm rate",
    "Macro f1 retention": "Macro f1 retention",
}


def model_order(models):
    order = list(MODEL_NAMES)
    return sorted(models, key=lambda m: (order.index(m) if m in order else len(order), m))


def _style_metrics(df: pd.DataFrame, caption: str):
    styler = df.style.set_caption(caption).format(precision=4, na_rep="–")
    ints = [c for c in df.columns if c in ("N", "support", "predicted", "TP", "FP", "FN", "TN")]
    if ints:
        styler = styler.format("{:,.0f}", subset=ints, na_rep="–")
    if len(df) > 1:
        for col in df.columns:
            if col in ints or not pd.api.types.is_numeric_dtype(df[col]) or df[col].nunique() < 2:
                continue
            raw = next((k for k, v in SHORT.items() if v == col), col)
            low = raw in LOWER_IS_BETTER or raw.endswith(" drop")
            best = df[col].min() if low else df[col].max()
            styler = styler.apply(lambda s, b=best: ["font-weight:bold; background-color:rgba(46,160,67,.25)"
                                                     if v == b else "" for v in s], subset=[col])
    return styler.set_table_styles([{"selector": "caption",
                                     "props": "caption-side:top; font-weight:bold; text-align:left"}])


def _style_heatmap(df: pd.DataFrame, caption: str, cmap="RdYlGn", vmin=0.0, vmax=1.0, fmt="{:.4f}"):
    value_cols = [c for c in df.columns if c != "support"]
    styler = df.style.set_caption(caption).format(fmt, subset=value_cols, na_rep="–")
    if "support" in df:
        styler = styler.format("{:,.0f}", subset=["support"])
    try:
        styler = styler.background_gradient(cmap=cmap, vmin=vmin, vmax=vmax, subset=value_cols, axis=None)
    except ImportError:  # matplotlib missing: plain table
        pass
    return styler.set_table_styles([{"selector": "caption",
                                     "props": "caption-side:top; font-weight:bold; text-align:left"}])


def _class_pivot(cls: pd.DataFrame, value: str, models: list[str]) -> pd.DataFrame:
    t = cls.pivot_table(index="class", columns="model", values=value, sort=False)
    t = t.reindex(columns=[m for m in models if m in t.columns])
    support = cls.groupby("class", sort=False)["support"].first()
    t.insert(0, "support", support)
    return t.rename(columns=MODEL_NAMES).rename_axis(columns=None)


def scenario_report(model_metrics, class_metrics, run, scenario, models=None):
    """The report pieces for one scenario, as (title, text lines, list of Stylers)."""
    mm = model_metrics[(model_metrics.run == run) & (model_metrics.scenario == scenario)]
    cm = class_metrics[(class_metrics.run == run) & (class_metrics.scenario == scenario)]
    if models is not None:
        mm, cm = mm[mm.model.isin(models)], cm[cm.model.isin(models)]
    if mm.empty:
        return f"{run} / {scenario}", ["No results for this scenario."], []
    models = model_order(mm.model.unique())
    noisy = scenario != CLEAN and (mm.population == "noisy").any()
    all_mm = mm[mm.population == "all"].set_index("model").reindex(models)
    all_cm = cm[cm.population == "all"]

    lines = []
    n = int(all_mm["N"].dropna().iloc[0]) if all_mm["N"].notna().any() else None
    noisy_n = mm.loc[mm.population == "noisy", "N"]
    noise_note = f", of which {int(noisy_n.iloc[0]):,} noisy" if len(noisy_n) else ""
    lines.append(f"**{describe_scenario(scenario)}**. {n:,} test rows{noise_note}. "
                 f"Models: {', '.join(MODEL_NAMES.get(m, m) for m in models)}.")

    f1 = all_mm["Macro f1"].dropna()
    if len(f1):
        best, worst = f1.idxmax(), f1.idxmin()
        lines.append(f"Best macro F1: **{MODEL_NAMES.get(best, best)}** ({f1[best]:.4f}); "
                     f"worst: {MODEL_NAMES.get(worst, worst)} ({f1[worst]:.4f}).")
    dr = all_mm["Detection rate (attack recall)"].dropna()
    fa = all_mm["False alarm rate (benign FPR)"].dropna()
    if len(dr) and len(fa):
        lines.append(f"Highest detection rate: {MODEL_NAMES.get(dr.idxmax(), dr.idxmax())} ({dr.max():.4f}); "
                     f"lowest false alarm rate: {MODEL_NAMES.get(fa.idxmin(), fa.idxmin())} ({fa.min():.4f}).")
    if len(all_cm):
        weakest = all_cm[all_cm.support > 0].sort_values("f1").groupby("model").head(1).set_index("model")
        parts = []
        for m in models:
            if m in weakest.index:
                r = weakest.loc[m]
                conf = f", mostly confused with {r.most_confused_as}" if r.get("most_confused_as") else ""
                parts.append(f"{MODEL_NAMES.get(m, m)}: {r['class']} (F1 {r.f1:.4f}{conf})")
        lines.append("Weakest class per model: " + "; ".join(parts) + ".")
    if noisy:
        nm = mm[mm.population == "noisy"].set_index("model").reindex(models)
        d = nm["Macro f1 drop"].dropna()
        if len(d):
            lines.append(f"On the noisy rows, the most robust model is **{MODEL_NAMES.get(d.idxmin(), d.idxmin())}** "
                         f"(macro F1 drop {d.min():+.4f}); the least robust is "
                         f"{MODEL_NAMES.get(d.idxmax(), d.idxmax())} ({d.max():+.4f}).")
        fr = nm["Flip rate"].dropna()
        if len(fr):
            lines.append(f"Flip rate on noisy rows ranges from {fr.min():.2%} ({MODEL_NAMES.get(fr.idxmin(), fr.idxmin())}) "
                         f"to {fr.max():.2%} ({MODEL_NAMES.get(fr.idxmax(), fr.idxmax())}).")
        ncm = cm[(cm.population == "noisy") & (cm.support > 0)].dropna(subset=["f1_drop"])
        if len(ncm):
            r = ncm.loc[ncm.f1_drop.idxmax()]
            lines.append(f"Biggest class F1 drop on noisy rows: {r['class']} with "
                         f"{MODEL_NAMES.get(r.model, r.model)} ({r.clean_f1:.4f} → {r.f1:.4f}).")
    elif scenario != CLEAN:
        lines.append("_Only the all-rows confusion matrix is available for this scenario, "
                     "so there is no noisy-rows breakdown._")

    tables = []
    t = all_mm[SUMMARY_COLUMNS].rename(index=MODEL_NAMES, columns=SHORT).rename_axis(None)
    tables.append(_style_metrics(t, "Model metrics on all rows (best per column highlighted)"))
    if noisy:
        nm = mm[mm.population == "noisy"].set_index("model").reindex(models)
        cols = [c for c in NOISY_COLUMNS if c in nm.columns and nm[c].notna().any()]
        t = nm[cols].rename(index=MODEL_NAMES, columns=SHORT).rename_axis(None)
        tables.append(_style_metrics(t, "Model metrics on the noisy rows only (drop = clean prediction − noisy)"))
    if len(all_cm):
        tables.append(_style_heatmap(_class_pivot(all_cm, "f1", models), "Per-class F1 on all rows"))
        tables.append(_style_heatmap(_class_pivot(all_cm, "recall", models), "Per-class recall on all rows"))
        tables.append(_style_heatmap(_class_pivot(all_cm, "precision", models), "Per-class precision on all rows"))
    if noisy:
        ncm = cm[cm.population == "noisy"]
        if ncm["f1_drop"].notna().any():
            span = max(0.05, float(np.nanmax(np.abs(ncm["f1_drop"].to_numpy()))))
            tables.append(_style_heatmap(_class_pivot(ncm, "f1_drop", models),
                                         "Per-class F1 drop on noisy rows (clean − noisy; red = worse)",
                                         cmap="RdYlGn_r", vmin=-span, vmax=span, fmt="{:+.4f}"))
        if ncm["flip_rate"].notna().any():
            tables.append(_style_heatmap(_class_pivot(ncm, "flip_rate", models),
                                         "Per-class flip rate on noisy rows (share whose prediction changed)",
                                         cmap="Reds", vmin=0, vmax=max(0.05, float(ncm["flip_rate"].max())),
                                         fmt="{:.2%}"))
    return f"{run} / {scenario}", lines, tables


def show_scenario(model_metrics, class_metrics, run, scenario, models=None):
    """Display a readable report for one scenario in a notebook cell."""
    from IPython.display import Markdown, display
    title, lines, tables = scenario_report(model_metrics, class_metrics, run, scenario, models)
    display(Markdown(f"### {title}\n\n" + "\n".join(f"- {l}" for l in lines)))
    for t in tables:
        display(t)


def show_class_detail(class_metrics, run, scenario, model, population="all"):
    """Every per-class column for one model in one scenario."""
    from IPython.display import display
    t = class_metrics[(class_metrics.run == run) & (class_metrics.scenario == scenario)
                      & (class_metrics.model == model) & (class_metrics.population == population)]
    t = t.drop(columns=KEYS).set_index("class").dropna(axis=1, how="all")
    display(_style_metrics(t, f"{run} / {scenario} / {MODEL_NAMES.get(model, model)} / {population} rows"))


def show_overview(model_metrics, run, metric="Macro f1", population="all"):
    """Scenario x model table of one metric for one run."""
    from IPython.display import display
    t = model_metrics[(model_metrics.run == run) & (model_metrics.population == population)]
    t = t.pivot(index="scenario", columns="model", values=metric)
    t = t.reindex(index=sorted(t.index, key=scenario_sort_key), columns=model_order(t.columns))
    t = t.rename(columns=MODEL_NAMES).rename_axis(index=None, columns=None)
    lo, hi = float(np.nanmin(t.to_numpy())), float(np.nanmax(t.to_numpy()))
    cmap = "RdYlGn_r" if metric in LOWER_IS_BETTER or metric.endswith(" drop") else "RdYlGn"
    display(_style_heatmap(t, f"{run}: {metric} ({population} rows)", cmap=cmap, vmin=lo, vmax=hi))


def run_sort_key(run):
    return (run.startswith("old_"), run)


def write_notebook(runs, path=NOTEBOOK_PATH):
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    mm, _ = load_report(runs, verbose=False)
    cells = [
        new_markdown_cell(
            "# Prediction report\n\n"
            "Generated by `python prediction_report.py --notebook`. Each scenario has its own cell, grouped by run.\n\n"
            "- **all rows**: the whole test set; **noisy rows**: only the rows the noise touched.\n"
            "- **drop** = metric of the clean prediction on the same rows − metric under noise (positive = worse).\n"
            "- **flip rate**: share of rows whose prediction changed from the clean prediction.\n"
            "- **evasion rate**: attacks detected on clean data that the noise made look Benign.\n\n"
            "The full tables are `model_metrics` and `class_metrics` (also saved in `report/`)."),
        new_code_cell(
            "from prediction_report import (load_report, show_scenario, show_overview, show_class_detail,\n"
            "                               build_report)\n\n"
            "REBUILD = False   # True: re-read prediction-cm/ and predictions/ (new files are picked up)\n"
            "model_metrics, class_metrics = load_report(rebuild=REBUILD)\n"
            "print(f\"{len(model_metrics):,} model rows, {len(class_metrics):,} class rows\")"),
        new_markdown_cell("## The DataFrames\n\n"
                          "Per-class metrics (one row per run × model × scenario × population × class):"),
        new_code_cell("class_metrics.head(12)"),
        new_markdown_cell("Model metrics per scenario (same columns as `evaluation-metric.csv`, plus robustness):"),
        new_code_cell("model_metrics.head(13)"),
    ]
    for run in sorted(runs, key=run_sort_key):
        scenarios = sorted(mm.loc[mm.run == run, "scenario"].unique(), key=scenario_sort_key)
        if not scenarios:
            continue
        cells.append(new_markdown_cell(f"## Run: `{run}`"))
        cells.append(new_code_cell(f"RUN = {run!r}\n"
                                   "show_overview(model_metrics, RUN, \"Macro f1\")\n"
                                   "show_overview(model_metrics, RUN, \"Macro f1 drop\", population=\"noisy\")"
                                   if (mm.loc[mm.run == run, "population"] == "noisy").any() else
                                   f"RUN = {run!r}\nshow_overview(model_metrics, RUN, \"Macro f1\")"))
        for scenario in scenarios:
            cells.append(new_code_cell(f"show_scenario(model_metrics, class_metrics, {run!r}, {scenario!r})"))
    cells.append(new_markdown_cell("## Drill down\n\nEvery per-class column for one model:"))
    first = sorted(runs, key=run_sort_key)[0]
    cells.append(new_code_cell(f"show_class_detail(class_metrics, {first!r}, 'gaussian-30', 'rf', population='noisy')"))

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "rapids", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nbformat.write(nb, path)
    return path


def execute_notebook(path=NOTEBOOK_PATH):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None,
                    help="runs to include; default: the runs that have predictions. 'all' = every run in prediction-cm/")
    ap.add_argument("--force", action="store_true", help="re-count every predictions file (ignore the cache)")
    ap.add_argument("--notebook", action="store_true", help=f"write {NOTEBOOK_PATH.name}")
    ap.add_argument("--execute", action="store_true", help="run the notebook so it opens with outputs")
    args = ap.parse_args(argv)

    every_run = sorted({p.name for p in CM_ROOT.iterdir() if p.is_dir()} |
                       {p.name for p in PREDICTIONS_ROOT.iterdir() if p.is_dir()})
    # the CSVs always cover every run; --runs only picks what the notebook shows
    build_report(None, force=args.force)
    if args.notebook:
        if args.runs is None:
            runs = sorted(p.name for p in PREDICTIONS_ROOT.iterdir() if p.is_dir())
        elif args.runs == ["all"]:
            runs = every_run
        else:
            runs = args.runs
        path = write_notebook(runs)
        print(f"Wrote {path.relative_to(ROOT)}")
        if args.execute:
            execute_notebook(path)
            print(f"Executed {path.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
