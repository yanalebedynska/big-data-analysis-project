import csv
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import (
    LinearRegression, RandomForestRegressor, GBTRegressor,
)
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, GBTClassifier,
)
from pyspark.ml.evaluation import RegressionEvaluator

from extract_title_basics import extract_title_basics


DATA_PATH = Path(
    r"C:\LPNU\4 course\OABD\dataset\title.basics.tsv.gz"
)

OUT = Path(__file__).resolve().parent / "lab5_mariia_results"
PLOTS = OUT / "plots"
MAX_PLOT_POINTS = 5000

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

GENRES = [
    "Drama", "Comedy", "Documentary", "Horror", "Action",
    "Thriller", "Romance", "Crime", "Animation",
]

REG_FEATURES = [
    "year_offset", "title_length", "title_words"
] + ["genre_" + g for g in GENRES]

CLS_FEATURES = [
    "year_offset", "title_length",
    "title_words", "runtimeMinutes",
]


def save_rows(filename, rows):
    OUT.mkdir(exist_ok=True)

    with (OUT / filename).open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def show_table(spark, rows, columns):
    table = spark.createDataFrame(rows).select(*columns)

    for column, dtype in table.dtypes:
        if dtype == "double":
            table = table.withColumn(
                column, F.round(F.col(column), 4)
            )

    table.show(30, truncate=False)


def prepare(spark):
    raw = extract_title_basics(
        spark, DATA_PATH.as_posix()
    )
    raw_count = raw.count()

    films = (
        raw.filter(
            (F.col("titleType") == "movie")
            & (F.col("isAdult") == 0)
            & F.col("tconst").isNotNull()
            & F.col("startYear").between(1990, 2025)
            & F.col("runtimeMinutes").between(40, 240)
            & F.col("genres").isNotNull()
            & (F.length(F.trim(F.col("genres"))) > 0)
        )
        .select(
            "tconst", "primaryTitle", "startYear",
            "runtimeMinutes", "genres"
        )
        .dropDuplicates(["tconst"])
        .withColumn(
            "genre_list", F.split("genres", ",")
        )
        .withColumn(
            "year_offset", F.col("startYear") - 1990
        )
        .withColumn(
            "title_length",
            F.length(
                F.coalesce("primaryTitle", F.lit(""))
            )
        )
        .withColumn(
            "title_words",
            F.when(
                F.length(
                    F.trim(
                        F.coalesce("primaryTitle", F.lit(""))
                    )
                ) == 0,
                0
            ).otherwise(
                F.size(
                    F.split(
                        F.trim(F.col("primaryTitle")),
                        r"\s+"
                    )
                )
            )
        )

        .withColumn(
            "label_reg",
            F.col("runtimeMinutes").cast("double")
        )
        .withColumn(
            "label_cls",
            F.array_contains(
                "genre_list", "Documentary"
            ).cast("double")
        )
    )

    for genre in GENRES:
        films = films.withColumn(
            "genre_" + genre,
            F.array_contains(
                "genre_list", genre
            ).cast("double")
        )

    films = films.cache()
    clean_count = films.count()

    print("\n=== DATA PREPARATION ===")
    print(
        f"Raw rows: {raw_count}; "
        f"eligible unique movies: {clean_count}"
    )

    films.groupBy("label_cls").count().orderBy(
        "label_cls"
    ).show()

    films.select(
        "startYear", "runtimeMinutes"
    ).summary("min", "mean", "max").show()

    return films, raw_count, clean_count


def take_rows(df, n):
    return (
        df.orderBy(F.xxhash64("tconst"), "tconst")
        .limit(n)
        .cache()
    )


def measure(predictions, task, target):
    if task == "regression":
        evaluator = RegressionEvaluator(
            labelCol=target,
            predictionCol="prediction"
        )

        p = predictions.select(
            target, "prediction"
        ).cache()

        scores = {
            metric: evaluator.setMetricName(metric).evaluate(p)
            for metric in ("rmse", "r2")
        }

        p.unpersist()
        return scores

    row = predictions.agg(*[
        F.sum(
            F.when(
                (F.col(target) == actual)
                & (F.col("prediction") == predicted),
                1
            ).otherwise(0)
        ).alias(name)

        for name, actual, predicted in [
            ("tn", 0, 0),
            ("fp", 0, 1),
            ("fn", 1, 0),
            ("tp", 1, 1),
        ]
    ]).first().asDict()

    tn, fp, fn, tp = (
        int(row[k]) for k in ("tn", "fp", "fn", "tp")
    )

    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0.0
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def experiment(
    spark, task, train, validation, test,
    features, estimators, history, loss_history
):
    target = (
        "label_reg"
        if task == "regression"
        else "label_cls"
    )

    if task == "regression":
        constant = train.agg(
            F.avg(target)
        ).first()[0]

        baseline_name = "Baseline_mean"

    else:
        constant = float(
            train.groupBy(target).count()
            .orderBy(F.desc("count"), target)
            .first()[0]
        )

        baseline_name = "Baseline_majority"

    fitted_models = []
    rows = []

    baseline = {
        "model": baseline_name,
        "fit_sec": 0.0
    }

    for split, df in [
        ("train", train),
        ("val", validation)
    ]:
        scores = measure(
            df.withColumn(
                "prediction", F.lit(constant)
            ),
            task,
            target
        )

        baseline.update({
            f"{split}_{k}": v
            for k, v in scores.items()
        })

    for name, estimator in estimators:
        print(
            f"Training {task}: {name} ...",
            flush=True
        )

        pipeline = Pipeline(stages=[
            VectorAssembler(
                inputCols=features,
                outputCol="raw_features"
            ),
            StandardScaler(
                inputCol="raw_features",
                outputCol="features",
                withMean=False,
                withStd=True
            ),
            estimator,
        ])

        started = perf_counter()
        fitted = pipeline.fit(train)

        result = {
            "model": name,
            "fit_sec": perf_counter() - started
        }

        for split, df in [
            ("train", train),
            ("val", validation)
        ]:
            scores = measure(
                fitted.transform(df),
                task,
                target
            )

            result.update({
                f"{split}_{k}": v
                for k, v in scores.items()
            })

        if name in (
            "LinearRegression",
            "LogisticRegression"
        ):
            summary = fitted.stages[-1].summary
            losses = list(summary.objectiveHistory)

            history.append({
                "model": name,
                "iterations": int(summary.totalIterations),
                "initial_objective": float(losses[0]),
                "final_objective": float(losses[-1]),
            })

            loss_history.extend({
                "model": name,
                "iteration": iteration,
                "objective": float(value),
            } for iteration, value in enumerate(losses))

        fitted_models.append(
            (name, fitted, result)
        )

    if task == "regression":
        best_name, best_model, _ = min(
            fitted_models,
            key=lambda x: x[2]["val_rmse"]
        )
    else:
        best_name, best_model, _ = max(
            fitted_models,
            key=lambda x: x[2]["val_f1"]
        )

    print(
        f"Selected by validation ({task}): "
        f"{best_name}"
    )

    scores = measure(
        test.withColumn(
            "prediction", F.lit(constant)
        ),
        task,
        target
    )

    baseline.update({
        f"test_{k}": v
        for k, v in scores.items()
    })
    rows.append(baseline)

    for name, fitted, result in fitted_models:
        scores = measure(
            fitted.transform(test),
            task,
            target
        )

        result.update({
            f"test_{k}": v
            for k, v in scores.items()
        })
        rows.append(result)

    save_rows(task + ".csv", rows)

    print(f"\n=== {task.upper()} RESULTS ===")

    if task == "regression":
        columns = [
            "model", "train_rmse", "val_rmse",
            "test_rmse", "test_r2", "fit_sec"
        ]
    else:
        columns = [
            "model", "train_f1", "val_f1",
            "test_accuracy", "test_precision",
            "test_recall", "test_f1", "fit_sec"
        ]

    show_table(spark, rows, columns)

    return best_name, best_model, rows

def save_figure(fig, filename):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = PLOTS / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved plot:", path)


def short_name(name):
    return {
        "Baseline_mean": "Baseline\n(середнє)",
        "Baseline_majority": "Baseline\n(більшість)",
        "LinearRegression": "Linear\nRegression",
        "LogisticRegression": "Logistic\nRegression",
        "RandomForestRegressor": "Random\nForest",
        "RandomForestClassifier": "Random\nForest",
        "GBTRegressor": "GBT",
        "GBTClassifier": "GBT",
    }.get(name, name)


def plot_regression_metrics(rows, best_name):
    x = np.arange(len(rows))
    labels = [short_name(row["model"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    for offset, split, label, color in [
        (-0.24, "train", "Train", "#2563eb"),
        (0.0, "val", "Validation", "#ea580c"),
        (0.24, "test", "Test", "#059669"),
    ]:
        values = [row[f"{split}_rmse"] for row in rows]
        bars = axes[0].bar(x + offset, values, 0.24, label=label, color=color)
        axes[0].bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    largest = max(row[f"{s}_rmse"] for row in rows for s in ("train", "val", "test"))
    axes[0].set_ylim(0, max(largest * 1.22, 1.0))
    axes[0].set_title("RMSE: менше — краще")
    axes[0].set_ylabel("RMSE, хвилини")
    axes[0].legend(ncol=3, fontsize=9, loc="upper right")

    values = [row["test_r2"] for row in rows]
    colors = ["#059669" if row["model"] == best_name else "#94a3b8" for row in rows]
    bars = axes[1].bar(x, values, 0.55, color=colors)
    axes[1].bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    axes[1].axhline(0, color="#475569", linewidth=1)
    axes[1].set_ylim(min(0.0, min(values)) - 0.08, max(1.0, max(values) + 0.1))
    axes[1].set_title("R² на Test: вище — краще")
    axes[1].set_ylabel("R²")

    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle(f"Регресія. Модель, обрана за Validation: {best_name}", fontsize=13)
    save_figure(fig, "01_regression_metrics.png")


def plot_classification_metrics(rows, best_name):
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 5.6))

    for offset, key, label, color in [
        (-0.285, "accuracy", "Accuracy", "#2563eb"),
        (-0.095, "precision", "Precision", "#ea580c"),
        (0.095, "recall", "Recall", "#059669"),
        (0.285, "f1", "F1", "#9333ea"),
    ]:
        values = [row[f"test_{key}"] for row in rows]
        bars = ax.bar(x + offset, values, 0.19, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_xticks(x, [short_name(row["model"]) for row in rows])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значення метрики")
    ax.set_title("Порівняння класифікаторів на Test")
    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.suptitle(f"Обрано за Validation: {best_name}. Позитивний клас: Documentary = 1", fontsize=12)
    save_figure(fig, "02_classification_metrics.png")


def plot_classification_f1(rows):
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 5.6))

    for offset, split, label, color in [
        (-0.24, "train", "Train", "#2563eb"),
        (0.0, "val", "Validation", "#ea580c"),
        (0.24, "test", "Test", "#059669"),
    ]:
        values = [row[f"{split}_f1"] for row in rows]
        bars = ax.bar(x + offset, values, 0.24, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_xticks(x, [short_name(row["model"]) for row in rows])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1 для Documentary = 1")
    ax.set_title("F1 на Train, Validation і Test")
    ax.legend(ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    save_figure(fig, "03_classification_f1.png")


def plot_optimization(loss_history):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, model, color in zip(
        axes,
        ["LinearRegression", "LogisticRegression"],
        ["#2563eb", "#9333ea"],
    ):
        points = sorted(
            (row for row in loss_history if row["model"] == model),
            key=lambda row: row["iteration"],
        )
        ax.plot(
            [row["iteration"] for row in points],
            [row["objective"] for row in points],
            marker="o", markersize=4, color=color,
        )
        ax.set_title(model)
        ax.set_xlabel("Ітерація (0 — початкове значення)")
        ax.set_ylabel("Цільова функція")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)

    fig.suptitle("Перебіг оптимізації на Train: objectiveHistory", fontsize=13)
    save_figure(fig, "04_optimization.png")


def plot_regression_errors(sample_rows, best_name):
    actual = np.array([row["label_reg"] for row in sample_rows], dtype=float)
    predicted = np.array([row["prediction"] for row in sample_rows], dtype=float)
    errors = predicted - actual
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))

    axes[0].scatter(actual, predicted, s=10, alpha=0.2, color="#2563eb", edgecolors="none")
    lower = min(actual.min(), predicted.min()) - 5
    upper = max(actual.max(), predicted.max()) + 5
    axes[0].plot([lower, upper], [lower, upper], "--", color="#dc2626", label="Ідеальний прогноз")
    axes[0].set_xlim(lower, upper)
    axes[0].set_ylim(lower, upper)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("Фактична тривалість, хв")
    axes[0].set_ylabel("Прогнозована тривалість, хв")
    axes[0].set_title("Фактичні значення та прогнози")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.2)

    axes[1].hist(errors, bins=40, color="#059669", edgecolor="white")
    axes[1].axvline(0, color="#dc2626", linestyle="--", label="Нульова похибка")
    axes[1].set_xlabel("Прогноз − факт, хв")
    axes[1].set_ylabel("Кількість фільмів")
    axes[1].set_title("Розподіл похибок прогнозу")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].set_axisbelow(True)

    fig.suptitle(f"{best_name}: підвибірка Test, n = {len(sample_rows):,}".replace(",", " "), fontsize=13)
    save_figure(fig, "05_regression_errors.png")


def plot_confusion_matrix(scores, best_name):
    matrix = np.array([
        [scores["tn"], scores["fp"]],
        [scores["fn"], scores["tp"]],
    ], dtype=int)
    totals = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(
        matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0
    ) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    labels = ["Інші (0)", "Documentary (1)"]

    for ax, values, title, normalized in [
        (axes[0], matrix, "Кількість записів", False),
        (axes[1], percentages, "Відсоток у межах справжнього класу", True),
    ]:
        maximum = 100 if normalized else max(int(matrix.max()), 1)
        picture = ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum)
        for row in range(2):
            for col in range(2):
                value = values[row, col]
                text = f"{value:.1f}%" if normalized else f"{int(value):,}".replace(",", " ")
                ax.text(col, row, text, ha="center", va="center", fontsize=13,
                        color="white" if value > maximum / 2 else "black")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Прогнозований клас")
        ax.set_ylabel("Справжній клас")
        ax.set_title(title, fontsize=11)
        fig.colorbar(picture, ax=ax, shrink=0.8)

    fig.suptitle(f"Матриця помилок на Test: {best_name}", fontsize=13)
    save_figure(fig, "06_confusion_matrix.png")


def plot_training_time(regression_rows, classification_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))

    for ax, rows, title, color in [
        (axes[0], regression_rows, "Регресія", "#2563eb"),
        (axes[1], classification_rows, "Класифікація", "#9333ea"),
    ]:
        models = [row for row in rows if not row["model"].startswith("Baseline_")]
        values = [row["fit_sec"] for row in models]
        x = np.arange(len(models))
        bars = ax.bar(x, values, 0.55, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_xticks(x, [short_name(row["model"]) for row in models])
        ax.set_ylim(0, max(max(values) * 1.2, 0.1))
        ax.set_ylabel("Час fit(), секунди")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle("Час навчання Pipeline: підготовка ознак + модель", fontsize=13)
    save_figure(fig, "07_training_time.png")


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    spark = (
        SparkSession.builder
        .appName("Lab5MariiaTitleBasics")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        films, raw_count, clean_count = prepare(spark)

        train = take_rows(
            films.filter(
                F.col("startYear") <= 2014
            ),
            60000
        )

        validation = take_rows(
            films.filter(
                F.col("startYear").between(2015, 2019)
            ),
            20000
        )

        test = take_rows(
            films.filter(
                F.col("startYear") >= 2020
            ),
            20000
        )

        split_rows = []

        for name, df in [
            ("train", train),
            ("validation", validation),
            ("test", test)
        ]:
            counts = {
                int(r["label_cls"]): r["count"]
                for r in df.groupBy(
                    "label_cls"
                ).count().collect()
            }

            n = sum(counts.values())

            if (
                n < 100
                or min(
                    counts.get(0, 0),
                    counts.get(1, 0)
                ) < 2
            ):
                raise ValueError(
                    f"Insufficient data/classes "
                    f"in {name}: {counts}"
                )

            split_rows.append({
                "split": name,
                "rows": n,
                "other": counts[0],
                "documentary": counts[1],
                "documentary_pct": 100 * counts[1] / n
            })

        films.unpersist()

        print("\n=== SPLITS AND CLASS DISTRIBUTION ===")
        show_table(
            spark,
            split_rows,
            [
                "split", "rows", "other",
                "documentary", "documentary_pct"
            ]
        )

        print("Regression features:", REG_FEATURES)
        print("Classification features:", CLS_FEATURES)

        save_rows("splits.csv", split_rows)

        save_rows(
            "data_overview.csv",
            [{
                "raw_rows": raw_count,
                "eligible_movies": clean_count
            }]
        )

        counts = {
            int(r["label_cls"]): r["count"]
            for r in train.groupBy(
                "label_cls"
            ).count().collect()
        }

        total = sum(counts.values())
        w0 = total / (2 * counts[0])
        w1 = total / (2 * counts[1])

        train = train.withColumn(
            "class_weight",
            F.when(
                F.col("label_cls") == 1, w1
            ).otherwise(w0)
        )

        print(
            f"Train class weights: "
            f"other={w0:.4f}; Documentary={w1:.4f}"
        )

        regressors = [
            (
                "LinearRegression",
                LinearRegression(
                    labelCol="label_reg",
                    solver="l-bfgs",
                    maxIter=50,
                    regParam=0.1,
                    standardization=False
                )
            ),
            (
                "RandomForestRegressor",
                RandomForestRegressor(
                    labelCol="label_reg",
                    numTrees=30,
                    maxDepth=7,
                    seed=42
                )
            ),
            (
                "GBTRegressor",
                GBTRegressor(
                    labelCol="label_reg",
                    maxIter=20,
                    maxDepth=4,
                    seed=42
                )
            ),
        ]

        classifiers = [
            (
                "LogisticRegression",
                LogisticRegression(
                    labelCol="label_cls",
                    weightCol="class_weight",
                    maxIter=50,
                    regParam=0.05,
                    standardization=False
                )
            ),
            (
                "RandomForestClassifier",
                RandomForestClassifier(
                    labelCol="label_cls",
                    weightCol="class_weight",
                    numTrees=30,
                    maxDepth=6,
                    seed=42
                )
            ),
            (
                "GBTClassifier",
                GBTClassifier(
                    labelCol="label_cls",
                    weightCol="class_weight",
                    maxIter=20,
                    maxDepth=4,
                    seed=42
                )
            ),
        ]

        history = []
        loss_history = []

        reg_name, reg_model, reg_results = experiment(
            spark,
            "regression",
            train,
            validation,
            test,
            REG_FEATURES,
            regressors,
            history,
            loss_history
        )

        cls_name, cls_model, cls_results = experiment(
            spark,
            "classification",
            train,
            validation,
            test,
            CLS_FEATURES,
            classifiers,
            history,
            loss_history
        )

        print("\n=== OPTIMIZATION OF LINEAR MODELS ===")

        show_table(
            spark,
            history,
            [
                "model", "iterations",
                "initial_objective", "final_objective"
            ]
        )
        save_rows("optimization.csv", history)
        save_rows("optimization_history.csv", loss_history)

        reg_predictions = reg_model.transform(test).select(
            "tconst", "primaryTitle", "label_reg", "prediction"
        ).cache()
        cls_predictions = cls_model.transform(test).select(
            "tconst", "primaryTitle", "label_cls", "prediction"
        ).cache()

        scores = measure(
            cls_predictions,
            "classification",
            "label_cls"
        )

        confusion = [
            {
                "actual": "other (0)",
                "pred_0": scores["tn"],
                "pred_1": scores["fp"]
            },
            {
                "actual": "Documentary (1)",
                "pred_0": scores["fn"],
                "pred_1": scores["tp"]
            },
        ]

        print(
            f"\n=== TEST CONFUSION MATRIX: "
            f"{cls_name} ==="
        )

        show_table(
            spark,
            confusion,
            ["actual", "pred_0", "pred_1"]
        )
        save_rows("confusion.csv", confusion)

        print(
            f"\n=== TEST EXAMPLES: {reg_name} ==="
        )

        reg_predictions.orderBy(
            "tconst"
        ).select(
            "primaryTitle",
            "label_reg",
            F.round(
                "prediction", 2
            ).alias("predicted_minutes")
        ).show(6, truncate=25)

        print(
            f"\n=== TEST EXAMPLES: {cls_name} ==="
        )

        cls_predictions.orderBy(
            "tconst"
        ).select(
            "primaryTitle",
            "label_cls",
            "prediction"
        ).show(6, truncate=25)

        print("\n=== SAVING PLOTS ===")
        plot_regression_metrics(reg_results, reg_name)
        plot_classification_metrics(cls_results, cls_name)
        plot_classification_f1(cls_results)
        plot_optimization(loss_history)

        sample_rows = [
            row.asDict()
            for row in reg_predictions.select(
                "tconst", "label_reg", "prediction"
            ).orderBy(
                F.xxhash64("tconst"), "tconst"
            ).limit(MAX_PLOT_POINTS).collect()
        ]
        for row in sample_rows:
            row["signed_error"] = row["prediction"] - row["label_reg"]

        save_rows("regression_plot_sample.csv", sample_rows)
        plot_regression_errors(sample_rows, reg_name)
        plot_confusion_matrix(scores, cls_name)
        plot_training_time(reg_results, cls_results)

        reg_predictions.unpersist()
        cls_predictions.unpersist()

        print("Saved results:", OUT)
        print("Saved plots:", PLOTS)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
