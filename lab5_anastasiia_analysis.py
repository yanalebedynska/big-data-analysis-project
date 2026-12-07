
import argparse
from pathlib import Path
from time import perf_counter

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier, LogisticRegression, RandomForestClassifier,
)
from pyspark.ml.feature import Imputer, ImputerModel, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import (
    GBTRegressor, LinearRegression, RandomForestRegressor,
)
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.sql.types import IntegerType, StringType, StructType


SEED = 42
FIRST_YEAR = 1990
VALIDATION_YEAR = 2015
TEST_YEAR = 2020
LAST_YEAR = 2024
LABEL = "genre_Documentary"
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
GENRES = ("Comedy", "Documentary", "Drama", "Horror", "Romance", "Thriller")
FILES = ("name.basics.tsv.gz", "title.basics.tsv.gz", "title.crew.tsv.gz")
DIRECTOR_FEATURES = (
    "year", "directors", "director_age_mean", "birth_year_coverage",
    "prior_movies_mean", "prior_movies_max",
)


SCHEMAS = {
    FILES[0]: ("nconst primaryName birthYear deathYear primaryProfession knownForTitles",
               {"birthYear", "deathYear"}),
    FILES[1]: ("tconst titleType primaryTitle originalTitle isAdult startYear endYear runtimeMinutes genres",
               {"isAdult", "startYear", "endYear", "runtimeMinutes"}),
    FILES[2]: ("tconst directors writers", set()),
}


def read_tsv(spark, directory, filename):
    fields, numeric = SCHEMAS[filename]
    schema = StructType()
    for field in fields.split():
        schema.add(field, IntegerType() if field in numeric else StringType())
    return (
        spark.read.schema(schema).option("header", True).option("enforceSchema", False).option("sep", "\t")
        .option("nullValue", r"\N").option("quote", "")
        .csv(str(directory / filename))
    )


def director_history(credits):
    # A year-valued frame ends at year-1, excluding every same-year credit.
    prior_years = Window.partitionBy("nconst").orderBy("year").rangeBetween(
        Window.unboundedPreceding, -1
    )
    return credits.withColumn("prior_movies", F.count("*").over(prior_years))


def prepare(spark, directory, sample_fraction):
    names = read_tsv(spark, directory, FILES[0]).select(
        "nconst", F.col("birthYear").alias("birth_year")
    ).filter(F.col("nconst").rlike(r"^nm[0-9]+$") & F.col("birth_year").isNotNull())
    # Collapse identical entries and treat conflicting birth years as unknown.
    names = names.groupBy("nconst").agg(
        F.when(F.min("birth_year") == F.max("birth_year"), F.min("birth_year"))
        .alias("birth_year")
    )
    titles = (
        read_tsv(spark, directory, FILES[1])
        .filter((F.col("titleType") == "movie") & (F.col("isAdult") == 0))
        .select(
            "tconst", F.col("startYear").alias("year"),
            F.col("runtimeMinutes").cast("double").alias("runtime"),
            F.split("genres", ",").alias("genres"),
        )
        .filter(F.col("tconst").rlike(r"^tt[0-9]+$") & F.col("year").between(1874, LAST_YEAR))
        .distinct()
    ).cache()
    if titles.groupBy("tconst").count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError("Conflicting movie rows share a tconst; fix the input before training.")
    director_rows = (
        read_tsv(spark, directory, FILES[2])
        .select("tconst", F.explode(F.split("directors", ",")).alias("nconst"))
        .filter(F.col("nconst").rlike(r"^nm[0-9]+$"))
    )
    credits = director_rows.distinct()

    eligible = titles.filter(
        (F.col("year") >= FIRST_YEAR) & F.col("runtime").between(40, 480)
        & (F.size("genres") > 0) & (F.element_at("genres", 1) != "")
    )
    print("Movie eligibility (before sampling):", flush=True)
    titles.filter(F.col("year") >= FIRST_YEAR).agg(
        F.count("*").alias("movies"),
        F.count(F.when(F.col("runtime").between(40, 480), 1)).alias("valid_runtime"),
        F.count(F.when(F.size("genres") > 0, 1)).alias("known_genres"),
    ).show()
    if sample_fraction < 1:
        # Sample target films by stable ID, after defining the complete history.
        bucket = F.pmod(F.xxhash64("tconst", F.lit(SEED)), F.lit(1_000_000))
        eligible = eligible.filter(bucket < int(sample_fraction * 1_000_000))

    print(f"Eligible films before director join: {eligible.count():,}", flush=True)
    expected = eligible.join(director_rows.select("tconst").distinct(), "tconst", "left_semi").count()
    history = director_history(credits.join(titles.select("tconst", "year"), "tconst"))
    people = director_features(eligible, history, names)
    films = eligible.join(people, "tconst")
    for genre in GENRES:
        films = films.withColumn(f"genre_{genre}", F.array_contains("genres", genre).cast("double"))
    films = films.drop("genres").persist()
    count = films.count()
    if count != expected:
        raise RuntimeError(f"Director feature join produced {count:,} films; expected {expected:,}.")
    print(f"Eligible films with director credits: {count:,} (verified by semi-join)", flush=True)
    titles.unpersist()
    return films


def director_features(eligible, history, names):
    people = (
        eligible.select("tconst", "year").join(history, ["tconst", "year"])
        .join(names, "nconst", "left")
        .withColumn("age", F.col("year") - F.col("birth_year"))
        .withColumn("age", F.when(F.col("age").between(12, 110), F.col("age")))
        .groupBy("tconst")
        .agg(
            F.count("*").alias("directors"),
            F.avg("age").alias("director_age_mean"),
            (F.count("age") / F.count("*")).alias("birth_year_coverage"),
            F.avg("prior_movies").alias("prior_movies_mean"),
            F.max("prior_movies").alias("prior_movies_max"),
        )
    )
    return people.withColumn("age_missing", F.col("director_age_mean").isNull().cast("double"))


def report_split(name, films):
    stats = films.agg(
        F.count("*").alias("n"),
        F.min("year").alias("first_year"),
        F.max("year").alias("last_year"),
        F.sum("genre_Documentary").alias("positive"),
        F.avg("age_missing").alias("missing_age"),
        F.avg("runtime").alias("mean_runtime"),
        F.stddev_pop("runtime").alias("runtime_sd"),
        F.avg("birth_year_coverage").alias("age_coverage"),
    ).first()
    if not stats.n or not 0 < stats.positive < stats.n or not stats.runtime_sd:
        raise ValueError(f"{name} needs both classes and nonconstant runtime; use a larger sample.")
    print(
        f"{name} {stats.first_year}-{stats.last_year}: n={stats.n:,}, "
        f"Documentary={int(stats.positive):,} ({stats.positive / stats.n:.1%}), "
        f"other={stats.n - int(stats.positive):,}, "
        f"missing director age={stats.missing_age:.1%}, mean age coverage={stats.age_coverage:.1%}, "
        f"mean runtime={stats.mean_runtime:.2f} min",
        flush=True,
    )
    return stats



def regression_metrics(frame):
    residual = F.col("prediction") - F.col("runtime")
    stats = frame.agg(
        F.avg(residual * residual).alias("mse"),
        F.var_pop("runtime").alias("variance"),
    ).first()
    return (stats.mse ** 0.5, 1 - stats.mse / stats.variance)


def classification_results(frame, thresholds=()):
    """Return unweighted binary metrics, with Documentary as the positive class."""
    actual = F.col(LABEL) == 1
    decisions = [F.col("score") >= t for t in thresholds] if thresholds else [F.col("prediction") == 1]
    counts = [F.count("*").alias("n"), F.count(F.when(actual, 1)).alias("positive")]
    for index, decision in enumerate(decisions):
        counts.extend([
            F.count(F.when(decision, 1)).alias(f"predicted_{index}"),
            F.count(F.when(actual & decision, 1)).alias(f"tp_{index}"),
        ])
    stats = frame.agg(*counts).first()
    results = []
    for index in range(len(decisions)):
        tp = stats[f"tp_{index}"]
        pp = stats[f"predicted_{index}"]
        fp, fn = pp - tp, stats.positive - tp
        tn = stats.n - tp - fp - fn
        metrics = (
            (tp + tn) / stats.n,
            tp / pp if pp else 0.0,
            tp / stats.positive,
            2 * tp / (pp + stats.positive),
        )
        results.append((metrics, (tn, fp, fn, tp)))
    return results


def print_table(rows, columns):
    print(f"{'Model / configuration':<33} " + " ".join(f"{column:>11}" for column in columns))
    for name, values in rows:
        cells = (f"{value:11.4f}" if isinstance(value, (float, int)) else f"{value:>11}" for value in values)
        print(f"{name:<33} " + " ".join(cells), flush=True)


def model_groups(classification):
    if classification:
        return (
            (LogisticRegression, {"maxIter": 40}, (
                {"regParam": 0.01, "weighted": True},
                {"regParam": 0.10, "weighted": True},
                {"regParam": 0.01, "weighted": False},
            )),
            (RandomForestClassifier, {"numTrees": 30, "seed": SEED}, (
                {"maxDepth": 6, "weighted": True},
                {"maxDepth": 4, "weighted": True},
                {"maxDepth": 6, "weighted": False},
            )),
            (GBTClassifier, {"maxIter": 20, "seed": SEED}, (
                {"maxDepth": 4, "weighted": True},
                {"maxDepth": 2, "weighted": True},
                {"maxDepth": 4, "weighted": False},
            )),
        )
    return (
        (LinearRegression, {"maxIter": 40}, ({"regParam": 0.1}, {"regParam": 0.01})),
        (RandomForestRegressor, {"numTrees": 30, "seed": SEED}, ({"maxDepth": 6}, {"maxDepth": 9})),
        (GBTRegressor, {"maxIter": 20, "seed": SEED}, ({"maxDepth": 4}, {"maxDepth": 6})),
    )


def fit(frame, stats, features, estimator_class, common, candidate, classification):
    options = candidate.copy()
    if options.pop("weighted", False):
        positives = stats.positive
        frame = frame.withColumn(
            "class_weight", F.when(F.col(LABEL) == 1, stats.n / (2 * positives))
            .otherwise(stats.n / (2 * (stats.n - positives)))
        )
        options["weightCol"] = "class_weight"
    label = LABEL if classification else "runtime"
    imputed_age = "director_age_imputed"
    vector_columns = [imputed_age if name == "director_age_mean" else name for name in features]
    stages = []
    if stats.age_coverage > 0:
        stages.append(Imputer(
            inputCols=["director_age_mean"], outputCols=[imputed_age], strategy="mean"
        ))
    else:
        # A tiny sample may have no valid ages. The coverage and missing flags remain available.
        vector_columns.remove(imputed_age)
    stages.extend([
        VectorAssembler(inputCols=vector_columns, outputCol="features"),
        estimator_class(labelCol=label, **common, **options),
    ])
    start = perf_counter()
    pipeline = Pipeline(stages=stages).fit(frame)
    return pipeline, perf_counter() - start, vector_columns


def scores(pipeline, frame):
    return pipeline.transform(frame).select(LABEL, vector_to_array("probability")[1].alias("score"))


def describe_fit(pipeline, columns):
    model = pipeline.stages[-1]
    if hasattr(model, "featureImportances"):
        top = sorted(zip(columns, model.featureImportances), key=lambda item: -item[1])[:3]
        print("  Tree importances: " + ", ".join(f"{name}={value:.3f}" for name, value in top))
    else:
        iterations = model.summary.totalIterations
        solver = " (normal equations)" if not iterations else ""
        print(f"  Solver iterations: {iterations}{solver}")
    if isinstance(pipeline.stages[0], ImputerModel):
        age = pipeline.stages[0].surrogateDF.first()[0]
        print(f"  Fitted mean age: {age:.2f}")


def tune(train, validation, stats, features, classification):
    finalists = []
    columns = ("Threshold", "Accuracy", "Precision", "Recall", "F1", "Fit sec") if classification else (
        "RMSE", "R2", "Fit sec"
    )
    print(f"\n{'CLASSIFICATION' if classification else 'REGRESSION'} VALIDATION SEARCH", flush=True)
    print("Classification probabilities are model scores; thresholds maximize validation F1."
          if classification else "Configurations ranked by validation RMSE.", flush=True)
    for estimator, common, candidates in model_groups(classification):
        name = estimator.__name__
        trials = []
        for number, config in enumerate(candidates, start=1):
            print(f"Fitting {name} candidate {number}: {common | config}", flush=True)
            pipeline, seconds, _ = fit(train, stats, features, estimator, common, config, classification)
            if classification:
                values = classification_results(scores(pipeline, validation), THRESHOLDS)
                index = max(range(len(THRESHOLDS)), key=lambda i: (values[i][0][3], -abs(THRESHOLDS[i] - 0.5)))
                val_metrics = values[index][0]
                threshold = THRESHOLDS[index]
                print(f"  Validation F1 at 0.50={values[THRESHOLDS.index(0.50)][0][3]:.4f}; "
                      f"best at {threshold:.2f}={val_metrics[3]:.4f}", flush=True)
            else:
                val_metrics = regression_metrics(pipeline.transform(validation))
                threshold = None
            trials.append((config, threshold, val_metrics, seconds, pipeline))

        print_table([
            (f"{name} #{i}", (*((threshold,) if classification else ()), *val, seconds))
            for i, (_, threshold, val, seconds, _) in enumerate(trials, start=1)
        ], columns)
        metric = (lambda trial: -trial[2][3]) if classification else (lambda trial: trial[2][0])
        config, threshold, val_metrics, seconds, pipeline = min(trials, key=metric)
        if classification:
            train_metrics = classification_results(scores(pipeline, train), (threshold,))[0][0]
        else:
            train_metrics = regression_metrics(pipeline.transform(train))
        print(f"  Selected {name}: {common | config}; fit={seconds:.2f}s", flush=True)
        finalists.append((estimator, common, config, threshold, train_metrics, val_metrics))

    rank = (lambda entry: -entry[5][3]) if classification else (lambda entry: entry[5][0])
    winner = min(finalists, key=rank)[0].__name__
    objective = "maximum validation Documentary F1" if classification else "minimum validation RMSE"
    print(f"LOCKED before test: {winner}, {objective}; ties retain grid order.", flush=True)
    return finalists, winner


def baseline(frame, stats, classification, positive=False):
    if classification:
        decision = float(positive or stats.positive > stats.n / 2)
        return classification_results(frame.withColumn("prediction", F.lit(decision)))[0]
    return regression_metrics(frame.withColumn("prediction", F.lit(stats.mean_runtime)))


def residual_report(predictions):
    print("Selected regression residuals (prediction minus actual, minutes):", flush=True)
    errors = predictions.withColumn("residual", F.col("prediction") - F.col("runtime"))
    errors.agg(
        F.avg("residual").alias("mean_bias"),
        F.avg(F.abs("residual")).alias("MAE"),
        F.percentile_approx("residual", [0.05, 0.50, 0.95]).alias("signed_p05_p50_p95"),
        F.percentile_approx(F.abs("residual"), 0.90).alias("p90_abs"),
    ).show(truncate=False)
    errors.withColumn(
        "actual_runtime", F.when(F.col("runtime") < 80, "40-79")
        .when(F.col("runtime") < 120, "80-119").otherwise("120-480")
    ).groupBy("actual_runtime").agg(
        F.count("*").alias("n"),
        F.round(F.avg("residual"), 2).alias("mean_bias"),
        F.round(F.sqrt(F.avg(F.col("residual") ** 2)), 2).alias("RMSE"),
    ).orderBy("actual_runtime").show()


def evaluate(finalists, winner, splits, initial_stats, refit_stats, features, classification):
    train, validation, development, test = splits
    metrics = ("Accuracy", "Precision", "Recall", "F1") if classification else ("RMSE", "R2")
    phase_rows = {"Train": [], "Validation": [], "Test": []}
    matrices = []
    for positive in ((False, True) if classification else (False,)):
        name = ("Always Documentary" if positive else "Majority baseline") if classification else "Mean baseline"
        for phase, frame, stats in (
            ("Train", train, initial_stats), ("Validation", validation, initial_stats),
            ("Test", test, refit_stats),
        ):
            result = baseline(frame, stats, classification, positive)
            if classification:
                values, matrix = result
                if phase == "Test":
                    matrices.append((name, matrix))
            else:
                values = result
            phase_rows[phase].append((name, values))

    half_threshold_rows = []
    for estimator, common, config, threshold, train_metrics, val_metrics in finalists:
        name = estimator.__name__
        print(f"Refitting locked {name} on train + validation", flush=True)
        pipeline, seconds, columns = fit(
            development, refit_stats, features, estimator, common, config, classification
        )
        print(f"  Refit time: {seconds:.2f}s", flush=True)
        describe_fit(pipeline, columns)
        if classification:
            selected, control = classification_results(scores(pipeline, test), (threshold, 0.50))
            test_metrics, matrix = selected
            matrices.append((name, matrix))
            half_threshold_rows.append((name, (threshold, test_metrics[3], control[0][3])))
        else:
            predictions = pipeline.transform(test)
            test_metrics = regression_metrics(predictions)
            if name == winner:
                residual_report(predictions)
        phase_rows["Train"].append((name, train_metrics))
        phase_rows["Validation"].append((name, val_metrics))
        phase_rows["Test"].append((name, test_metrics))

    for phase, rows in phase_rows.items():
        print(f"\n{phase} {'classification' if classification else 'regression'} metrics", flush=True)
        print_table(rows, metrics)
    test_results = dict(phase_rows["Test"])
    best_test = test_results[winner]
    best_validation = dict(phase_rows["Validation"])[winner]
    best_train = dict(phase_rows["Train"])[winner]
    if classification:
        print("\nTest confusion matrices (rows actual Other/Documentary, columns predicted Other/Documentary)")
        print_table(matrices, ("TN", "FP", "FN", "TP"))
        print("\nFixed 0.50 comparison on the same refitted models; selection remains frozen")
        print_table(half_threshold_rows, ("Threshold", "Tuned F1", "F1 at 0.50"))
        baseline_gain = best_test[3] - test_results["Always Documentary"][3]
        print(f"Validation winner {winner}: test F1={best_test[3]:.4f}; "
              f"gain vs always Documentary={baseline_gain:+.4f}; "
              f"validation minus train F1={best_validation[3] - best_train[3]:+.4f}.")
    else:
        baseline_gain = test_results["Mean baseline"][0] - best_test[0]
        print(f"Validation winner {winner}: test RMSE={best_test[0]:.4f} min; "
              f"gain vs mean={baseline_gain:+.4f} min; "
              f"validation minus train RMSE={best_validation[0] - best_train[0]:+.4f} min.")
    print("Train and validation scores use the train-only fit. Test uses the train+validation refit; "
          "time drift and refitting affect comparisons with test.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "datasets" / "imdb")
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    if not 0.000001 <= args.sample_fraction <= 1:
        parser.error("--sample-fraction must be in [0.000001, 1]")
    directory = args.dataset_dir.resolve()
    missing = [str(directory / filename) for filename in FILES if not (directory / filename).is_file()]
    if missing:
        parser.error("Missing IMDb files: " + ", ".join(missing))

    spark = (
        SparkSession.builder.appName("IMDbLab5Anastasiia").master(args.master)
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        print(f"Spark {spark.version}; data={directory}; seed={SEED}; sample={args.sample_fraction}", flush=True)
        print("Population: non-adult IMDb movies with director credits, known genres "
              "and runtime 40-480 min. Same-year credits are excluded from history.", flush=True)
        print("Retrospective release-metadata evaluation. Earlier holdout releases can supply "
              "credits for later releases; IMDb metadata comes from one current snapshot.", flush=True)
        films = prepare(spark, directory, args.sample_fraction)
        train = films.filter(F.col("year") < VALIDATION_YEAR)
        validation = films.filter(F.col("year").between(VALIDATION_YEAR, TEST_YEAR - 1))
        development = films.filter(F.col("year") < TEST_YEAR)
        test = films.filter(F.col("year") >= TEST_YEAR)
        initial_stats = report_split("Train", train)
        report_split("Validation", validation)
        base = [*DIRECTOR_FEATURES, "age_missing"]
        regression_features = [*base, *(f"genre_{genre}" for genre in GENRES)]
        classification_features = [*base, "runtime"]
        print("Train feature diagnostics before imputation:", flush=True)
        train.select(*regression_features, "runtime").summary("min", "max", "stddev").show(3, truncate=False)
        regression, reg_winner = tune(train, validation, initial_stats, regression_features, False)
        classification, cls_winner = tune(train, validation, initial_stats, classification_features, True)

        refit_stats = report_split("Refit", development)
        report_split("Test", test)
        splits = (train, validation, development, test)
        evaluate(regression, reg_winner, splits, initial_stats, refit_stats, regression_features, False)
        evaluate(classification, cls_winner, splits, initial_stats, refit_stats, classification_features, True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
