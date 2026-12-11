import os
import sys
import csv
from time import perf_counter

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, lit, count, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.regression import (
    LinearRegression, DecisionTreeRegressor, RandomForestRegressor, GBTRegressor
)
from pyspark.ml.classification import (
    LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, GBTClassifier
)
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator

from lab5_roman_ml_data import prepare_ml_data, FEATURES


SEED = 42

spark = SparkSession.builder \
    .appName("IMDbCrewMachineLearning") \
    .master("local[*]") \
    .config("spark.driver.memory", "6g") \
    .config("spark.sql.shuffle.partitions", "16") \
    .config("spark.ui.showConsoleProgress", "false") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


dataset_path = "/Users/roman/Documents/оавд/dataset"
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "roman")


print("DATA PREPARATION")

data = prepare_ml_data(spark, dataset_path).cache()

print("Number of rows:", data.count())
print("Number of features:", len(FEATURES))
print("Features:", FEATURES)

print("\nMISSING RUNTIME VALUES:", data.filter(col("runtimeMinutes").isNull()).count())

print("\nFEATURE STATISTICS")
data.select(
    "averageRating", "directorsCount", "writersCount", "directorMovies",
    "writerMovies", "startYear", "runtimeMinutes", "logVotes"
).describe().show()

print("CLASS BALANCE (highRating = averageRating >= 7.0)")
data.groupBy("highRating").agg(
    count("*").alias("count")
).withColumn(
    "percent", col("count") * 100 / data.count()
).orderBy("highRating").show()

train_df, test_df = data.randomSplit([0.8, 0.2], seed=SEED)
train_df = train_df.cache()
test_df = test_df.cache()

print("Train rows:", train_df.count())
print("Test rows:", test_df.count())


# Common preprocessing: fill missing runtime, assemble and scale the features
input_features = ["runtimeImputed" if name == "runtimeMinutes" else name for name in FEATURES]

preprocessing = [
    Imputer(inputCols=["runtimeMinutes"], outputCols=["runtimeImputed"], strategy="median"),
    VectorAssembler(inputCols=input_features, outputCol="rawFeatures"),
    StandardScaler(inputCol="rawFeatures", outputCol="features", withMean=True, withStd=True)
]


def train_model(model, df):
    start = perf_counter()
    pipeline_model = Pipeline(stages=preprocessing + [model]).fit(df)
    return pipeline_model, perf_counter() - start


def print_importances(model):
    top = sorted(zip(input_features, model.featureImportances.toArray()), key=lambda item: -item[1])[:5]
    print("  Top-5 feature importances:", ", ".join(f"{name}={value:.3f}" for name, value in top))


def save_to_csv(rows, columns, file_name):
    os.makedirs(output_path, exist_ok=True)

    with open(os.path.join(output_path, file_name), "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


# ---------------------------------------------------------------- REGRESSION

print("\n================ REGRESSION: predicting averageRating ================")

rmse_evaluator = RegressionEvaluator(labelCol="averageRating", metricName="rmse")
r2_evaluator = RegressionEvaluator(labelCol="averageRating", metricName="r2")

regression_models = [
    ("LinearRegression", LinearRegression(
        labelCol="averageRating", maxIter=100, regParam=0.01, solver="l-bfgs")),
    ("DecisionTreeRegressor", DecisionTreeRegressor(
        labelCol="averageRating", maxDepth=8, seed=SEED)),
    ("RandomForestRegressor", RandomForestRegressor(
        labelCol="averageRating", numTrees=50, maxDepth=10, seed=SEED)),
    ("GBTRegressor", GBTRegressor(
        labelCol="averageRating", maxIter=50, maxDepth=5, seed=SEED)),
]

# Baseline: always predict the mean rating of the train set
mean_rating = train_df.agg(avg("averageRating")).first()[0]
baseline_test = test_df.withColumn("prediction", lit(mean_rating))
regression_results = [(
    "Baseline (mean)", 0.0,
    rmse_evaluator.evaluate(train_df.withColumn("prediction", lit(mean_rating))),
    rmse_evaluator.evaluate(baseline_test),
    0.0,
    r2_evaluator.evaluate(baseline_test)
)]

for name, model in regression_models:
    print(f"\nTraining {name}")
    pipeline_model, seconds = train_model(model, train_df)
    fitted = pipeline_model.stages[-1]

    train_pred = pipeline_model.transform(train_df)
    test_pred = pipeline_model.transform(test_df)

    train_rmse = rmse_evaluator.evaluate(train_pred)
    test_rmse = rmse_evaluator.evaluate(test_pred)
    train_r2 = r2_evaluator.evaluate(train_pred)
    test_r2 = r2_evaluator.evaluate(test_pred)

    print(f"  Training time: {seconds:.1f} s")
    print(f"  Train RMSE={train_rmse:.4f}, R2={train_r2:.4f} | Test RMSE={test_rmse:.4f}, R2={test_r2:.4f}")

    if name == "LinearRegression":
        history = fitted.summary.objectiveHistory
        print(f"  Iterations: {fitted.summary.totalIterations}")
        print("  Loss by iteration:", ", ".join(f"{value:.4f}" for value in history[:3]),
              "...", ", ".join(f"{value:.4f}" for value in history[-3:]))
        top = sorted(zip(input_features, fitted.coefficients.toArray()), key=lambda item: -abs(item[1]))[:5]
        print("  Top-5 coefficients:", ", ".join(f"{name}={value:+.3f}" for name, value in top))
    elif name == "GBTRegressor":
        # Error after each boosting iteration shows how the model learns
        train_vectors = pipeline_model.transform(train_df)
        test_vectors = pipeline_model.transform(test_df)
        train_loss = fitted.evaluateEachIteration(train_vectors, "squared")
        test_loss = fitted.evaluateEachIteration(test_vectors, "squared")
        print("  RMSE by iteration (train / test):")
        for i in [0, 4, 9, 19, 29, 39, 49]:
            print(f"    iteration {i + 1:>2}: {train_loss[i] ** 0.5:.4f} / {test_loss[i] ** 0.5:.4f}")
        print_importances(fitted)
    else:
        print(f"  Tree depth: {fitted.depth if hasattr(fitted, 'depth') else fitted.getMaxDepth()}")
        print_importances(fitted)

    regression_results.append((name, seconds, train_rmse, test_rmse, train_r2, test_r2))

regression_columns = ["model", "trainTimeSec", "trainRMSE", "testRMSE", "trainR2", "testR2"]

print("\nREGRESSION RESULTS")
spark.createDataFrame(
    [(n, round(t, 1), round(a, 4), round(b, 4), round(c, 4), round(d, 4))
     for n, t, a, b, c, d in regression_results],
    regression_columns
).show(truncate=False)


# ------------------------------------------------------------ CLASSIFICATION

print("\n================ CLASSIFICATION: predicting highRating (rating >= 7.0) ================")

def class_metrics(predictions):
    evaluator = MulticlassClassificationEvaluator(labelCol="highRating", metricLabel=1.0)
    return (
        evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"}),
        evaluator.evaluate(predictions, {evaluator.metricName: "precisionByLabel"}),
        evaluator.evaluate(predictions, {evaluator.metricName: "recallByLabel"}),
        evaluator.evaluate(predictions, {evaluator.metricName: "fMeasureByLabel"}),
    )


classification_models = [
    ("LogisticRegression", LogisticRegression(
        labelCol="highRating", weightCol="classWeight", maxIter=100, regParam=0.01)),
    ("DecisionTreeClassifier", DecisionTreeClassifier(
        labelCol="highRating", weightCol="classWeight", maxDepth=8, seed=SEED)),
    ("RandomForestClassifier", RandomForestClassifier(
        labelCol="highRating", weightCol="classWeight", numTrees=50, maxDepth=10, seed=SEED)),
    ("GBTClassifier", GBTClassifier(
        labelCol="highRating", weightCol="classWeight", maxIter=50, maxDepth=5, seed=SEED)),
]

# Classes are imbalanced, so rare high-rated movies get a bigger weight
positive_share = train_df.agg(avg("highRating")).first()[0]
print(f"Share of high-rated movies in train: {positive_share:.4f}")
print(f"Class weights: 0 -> {0.5 / (1 - positive_share):.4f}, 1 -> {0.5 / positive_share:.4f}")

train_df = train_df.withColumn(
    "classWeight",
    when(col("highRating") == 1.0, 0.5 / positive_share).otherwise(0.5 / (1 - positive_share))
)

# Baseline: always predict the most frequent class
majority = train_df.groupBy("highRating").count().orderBy(col("count").desc()).first()["highRating"]
baseline_acc = test_df.filter(col("highRating") == majority).count() / test_df.count()
classification_results = [("Baseline (majority)", 0.0, baseline_acc, baseline_acc, 0.0, 0.0, 0.0)]

for name, model in classification_models:
    print(f"\nTraining {name}")
    pipeline_model, seconds = train_model(model, train_df)
    fitted = pipeline_model.stages[-1]

    train_pred = pipeline_model.transform(train_df)
    test_pred = pipeline_model.transform(test_df)

    train_acc = class_metrics(train_pred)[0]
    accuracy, precision, recall, f1 = class_metrics(test_pred)

    print(f"  Training time: {seconds:.1f} s")
    print(f"  Train accuracy={train_acc:.4f} | Test accuracy={accuracy:.4f}, "
          f"precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}")

    if name == "LogisticRegression":
        history = fitted.summary.objectiveHistory
        print(f"  Iterations: {fitted.summary.totalIterations}")
        print("  Loss by iteration:", ", ".join(f"{value:.4f}" for value in history[:3]),
              "...", ", ".join(f"{value:.4f}" for value in history[-3:]))
        print(f"  Train AUC: {fitted.summary.areaUnderROC:.4f}")
    else:
        print_importances(fitted)

    print("  Confusion matrix on test (rows - actual, columns - predicted):")
    test_pred.groupBy("highRating").pivot("prediction", [0.0, 1.0]).count() \
        .orderBy("highRating").fillna(0).show()

    classification_results.append((name, seconds, train_acc, accuracy, precision, recall, f1))

classification_columns = ["model", "trainTimeSec", "trainAccuracy", "testAccuracy",
                          "precision", "recall", "f1"]

print("\nCLASSIFICATION RESULTS (precision, recall, F1 for class highRating = 1)")
spark.createDataFrame(
    [(n, round(t, 1), round(a, 4), round(b, 4), round(c, 4), round(d, 4), round(e, 4))
     for n, t, a, b, c, d, e in classification_results],
    classification_columns
).show(truncate=False)


print("SAVING RESULTS TO CSV")
save_to_csv(regression_results, regression_columns, "lab5_regression_results.csv")
print("lab5_regression_results.csv saved")
save_to_csv(classification_results, classification_columns, "lab5_classification_results.csv")
print("lab5_classification_results.csv saved")

spark.stop()
