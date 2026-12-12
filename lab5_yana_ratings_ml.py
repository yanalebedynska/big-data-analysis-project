import os
import sys
import time
import matplotlib.pyplot as plt

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor,
    GBTRegressor
)
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    GBTClassifier
)
from pyspark.ml.evaluation import RegressionEvaluator

from lab3_yana_ratings import read_ratings


spark = SparkSession.builder \
    .appName("IMDbRatingsML") \
    .master("local[1]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


ratings_path = r"I:\4 курс\1 семестр\ОАВД\dataset\title.ratings.tsv.gz"
basics_path = r"I:\4 курс\1 семестр\ОАВД\dataset\title.basics.tsv.gz"

output_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "output",
    "lab5_yana"
)

os.makedirs(output_path, exist_ok=True)


basics_schema = StructType([
    StructField("tconst", StringType(), True),
    StructField("titleType", StringType(), True),
    StructField("primaryTitle", StringType(), True),
    StructField("originalTitle", StringType(), True),
    StructField("isAdult", IntegerType(), True),
    StructField("startYear", IntegerType(), True),
    StructField("endYear", IntegerType(), True),
    StructField("runtimeMinutes", IntegerType(), True),
    StructField("genres", StringType(), True)
])


ratings_df = read_ratings(
    spark,
    ratings_path
)


basics_df = spark.read \
    .option("header", True) \
    .option("sep", "\t") \
    .option("nullValue", "\\N") \
    .schema(basics_schema) \
    .csv(basics_path)


films_df = ratings_df.join(
    basics_df,
    on="tconst",
    how="inner"
).filter(
    (F.col("titleType") == "movie") &
    (F.col("isAdult") == 0) &
    (F.col("startYear").between(1990, 2025)) &
    (F.col("runtimeMinutes").between(40, 240)) &
    (F.col("genres").isNotNull()) &
    (F.col("primaryTitle").isNotNull()) &
    (F.col("averageRating").isNotNull()) &
    (F.col("numVotes") >= 100)
).dropDuplicates(
    ["tconst"]
)


films_df = films_df \
    .withColumn(
        "label_reg",
        F.col("averageRating").cast("double")
    ) \
    .withColumn(
        "label_cls",
        (F.col("averageRating") >= 8.0).cast("double")
    ) \
    .withColumn(
        "yearOffset",
        (F.col("startYear") - 1990).cast("double")
    ) \
    .withColumn(
        "runtime",
        F.col("runtimeMinutes").cast("double")
    ) \
    .withColumn(
        "logVotes",
        F.log1p(F.col("numVotes"))
    ) \
    .withColumn(
        "titleLength",
        F.length(F.col("primaryTitle")).cast("double")
    ) \
    .withColumn(
        "titleWords",
        F.size(
            F.split(
                F.trim(F.col("primaryTitle")),
                "\\s+"
            )
        ).cast("double")
    )


genres = [
    "Drama",
    "Comedy",
    "Documentary",
    "Horror",
    "Action",
    "Thriller",
    "Romance",
    "Crime",
    "Animation"
]


for genre in genres:
    films_df = films_df.withColumn(
        f"genre_{genre}",
        F.array_contains(
            F.split(F.col("genres"), ","),
            genre
        ).cast("double")
    )


feature_columns = [
    "yearOffset",
    "runtime",
    "logVotes",
    "titleLength",
    "titleWords"
] + [
    f"genre_{genre}"
    for genre in genres
]


assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)


data_df = assembler.transform(
    films_df
).select(
    "tconst",
    "primaryTitle",
    "startYear",
    "label_reg",
    "label_cls",
    "features"
).cache()


total_count = data_df.count()


print("\nDATA PREPARATION")

print(
    "Prepared movies:",
    total_count
)


data_df.select(
    "primaryTitle",
    "startYear",
    "label_reg",
    "label_cls"
).show(
    10,
    truncate=False
)


class_rows = data_df.groupBy(
    "label_cls"
).count().orderBy(
    "label_cls"
).collect()


class_0 = 0
class_1 = 0

for row in class_rows:

    if row["label_cls"] == 0.0:
        class_0 = row["count"]

    if row["label_cls"] == 1.0:
        class_1 = row["count"]


print("\nCLASS DISTRIBUTION")

print(
    "Rating < 8:",
    class_0
)

print(
    "Rating >= 8:",
    class_1
)

print(
    "High rating share:",
    round(
        class_1 / total_count * 100,
        2
    ),
    "%"
)


plt.figure(
    figsize=(6, 4)
)

plt.bar(
    ["Rating < 8", "Rating >= 8"],
    [class_0, class_1]
)

plt.ylabel(
    "Number of movies"
)

plt.title(
    "Class distribution"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "class_distribution.png"
    ),
    dpi=200
)

plt.close()


train_df, test_df = data_df.randomSplit(
    [0.8, 0.2],
    seed=42
)

train_df = train_df.cache()
test_df = test_df.cache()

train_count = train_df.count()
test_count = test_df.count()


print("\nTRAIN TEST SPLIT")

print(
    "Train:",
    train_count
)

print(
    "Test:",
    test_count
)


train_classes = train_df.groupBy(
    "label_cls"
).count().collect()


train_class_0 = 0
train_class_1 = 0

for row in train_classes:

    if row["label_cls"] == 0.0:
        train_class_0 = row["count"]

    if row["label_cls"] == 1.0:
        train_class_1 = row["count"]


weight_0 = (
    train_count /
    (2 * train_class_0)
)

weight_1 = (
    train_count /
    (2 * train_class_1)
)


train_df = train_df.withColumn(
    "classWeight",
    F.when(
        F.col("label_cls") == 1.0,
        F.lit(weight_1)
    ).otherwise(
        F.lit(weight_0)
    )
)


print("\nCLASS WEIGHTS")

print(
    "Class 0:",
    round(weight_0, 4)
)

print(
    "Class 1:",
    round(weight_1, 4)
)


rmse_evaluator = RegressionEvaluator(
    labelCol="label_reg",
    predictionCol="prediction",
    metricName="rmse"
)

r2_evaluator = RegressionEvaluator(
    labelCol="label_reg",
    predictionCol="prediction",
    metricName="r2"
)


regression_algorithms = [
    (
        "Linear Regression",
        LinearRegression(
            featuresCol="features",
            labelCol="label_reg",
            maxIter=30,
            regParam=0.01
        )
    ),
    (
        "Random Forest",
        RandomForestRegressor(
            featuresCol="features",
            labelCol="label_reg",
            numTrees=20,
            maxDepth=6,
            seed=42
        )
    ),
    (
        "GBT Regressor",
        GBTRegressor(
            featuresCol="features",
            labelCol="label_reg",
            maxIter=15,
            maxDepth=4,
            seed=42
        )
    )
]


regression_results = []
regression_models = {}


print("\nREGRESSION MODELS")


for name, algorithm in regression_algorithms:

    print(
        "Training:",
        name
    )

    start_time = time.time()

    model = algorithm.fit(
        train_df
    )

    training_time = (
        time.time() -
        start_time
    )

    train_predictions = model.transform(
        train_df
    )

    test_predictions = model.transform(
        test_df
    )

    train_rmse = rmse_evaluator.evaluate(
        train_predictions
    )

    test_rmse = rmse_evaluator.evaluate(
        test_predictions
    )

    train_r2 = r2_evaluator.evaluate(
        train_predictions
    )

    test_r2 = r2_evaluator.evaluate(
        test_predictions
    )

    regression_results.append(
        (
            name,
            train_rmse,
            test_rmse,
            train_r2,
            test_r2,
            training_time
        )
    )

    regression_models[name] = model


regression_table = spark.createDataFrame(
    [
        (
            row[0],
            round(row[1], 4),
            round(row[2], 4),
            round(row[3], 4),
            round(row[4], 4),
            round(row[5], 2)
        )
        for row in regression_results
    ],
    [
        "Model",
        "RMSE Train",
        "RMSE Test",
        "R2 Train",
        "R2 Test",
        "Time"
    ]
)


print("\nREGRESSION RESULTS")

regression_table.show(
    truncate=False
)


best_regression = min(
    regression_results,
    key=lambda row: row[2]
)


print(
    "Best regression model:",
    best_regression[0]
)


regression_names = [
    row[0]
    for row in regression_results
]

regression_train_rmse = [
    row[1]
    for row in regression_results
]

regression_test_rmse = [
    row[2]
    for row in regression_results
]


x = range(
    len(regression_names)
)

width = 0.35


plt.figure(
    figsize=(8, 5)
)

plt.bar(
    [i - width / 2 for i in x],
    regression_train_rmse,
    width,
    label="Train"
)

plt.bar(
    [i + width / 2 for i in x],
    regression_test_rmse,
    width,
    label="Test"
)

plt.xticks(
    list(x),
    regression_names,
    rotation=10
)

plt.ylabel(
    "RMSE"
)

plt.title(
    "Regression RMSE"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "regression_rmse.png"
    ),
    dpi=200
)

plt.close()


plt.figure(
    figsize=(7, 4)
)

plt.bar(
    regression_names,
    [
        row[4]
        for row in regression_results
    ]
)

plt.ylabel(
    "R²"
)

plt.title(
    "Regression R² on Test"
)

plt.xticks(
    rotation=10
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "regression_r2.png"
    ),
    dpi=200
)

plt.close()


def classification_metrics(
    predictions
):

    rows = predictions.groupBy(
        "label_cls",
        "prediction"
    ).count().collect()

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for row in rows:

        actual = int(
            row["label_cls"]
        )

        predicted = int(
            row["prediction"]
        )

        count = row["count"]

        if actual == 1 and predicted == 1:
            tp += count

        elif actual == 0 and predicted == 0:
            tn += count

        elif actual == 0 and predicted == 1:
            fp += count

        elif actual == 1 and predicted == 0:
            fn += count


    total = (
        tp +
        tn +
        fp +
        fn
    )


    accuracy = (
        (tp + tn) / total
        if total > 0
        else 0
    )


    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0
    )


    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )


    f1 = (
        2 *
        precision *
        recall /
        (precision + recall)
        if (precision + recall) > 0
        else 0
    )


    return (
        accuracy,
        precision,
        recall,
        f1,
        tn,
        fp,
        fn,
        tp
    )


classification_algorithms = [
    (
        "Logistic Regression",
        LogisticRegression(
            featuresCol="features",
            labelCol="label_cls",
            weightCol="classWeight",
            maxIter=30,
            regParam=0.01
        )
    ),
    (
        "Random Forest",
        RandomForestClassifier(
            featuresCol="features",
            labelCol="label_cls",
            weightCol="classWeight",
            numTrees=20,
            maxDepth=6,
            seed=42
        )
    ),
    (
        "GBT Classifier",
        GBTClassifier(
            featuresCol="features",
            labelCol="label_cls",
            weightCol="classWeight",
            maxIter=15,
            maxDepth=4,
            seed=42
        )
    )
]


classification_results = []
classification_models = {}


print("\nCLASSIFICATION MODELS")


for name, algorithm in classification_algorithms:

    print(
        "Training:",
        name
    )

    start_time = time.time()

    model = algorithm.fit(
        train_df
    )

    training_time = (
        time.time() -
        start_time
    )

    train_predictions = model.transform(
        train_df
    )

    test_predictions = model.transform(
        test_df
    )

    train_metrics = classification_metrics(
        train_predictions
    )

    test_metrics = classification_metrics(
        test_predictions
    )


    classification_results.append(
        (
            name,
            train_metrics[0],
            train_metrics[1],
            train_metrics[2],
            train_metrics[3],
            test_metrics[0],
            test_metrics[1],
            test_metrics[2],
            test_metrics[3],
            training_time,
            test_metrics[4],
            test_metrics[5],
            test_metrics[6],
            test_metrics[7]
        )
    )

    classification_models[name] = model


classification_table = spark.createDataFrame(
    [
        (
            row[0],
            round(row[5], 4),
            round(row[6], 4),
            round(row[7], 4),
            round(row[8], 4),
            round(row[4], 4),
            round(row[9], 2)
        )
        for row in classification_results
    ],
    [
        "Model",
        "Accuracy Test",
        "Precision Test",
        "Recall Test",
        "F1 Test",
        "F1 Train",
        "Time"
    ]
)


print("\nCLASSIFICATION RESULTS")

classification_table.show(
    truncate=False
)


best_classification = max(
    classification_results,
    key=lambda row: row[8]
)


print(
    "Best classification model:",
    best_classification[0]
)


classification_names = [
    row[0]
    for row in classification_results
]


accuracy_values = [
    row[5]
    for row in classification_results
]

precision_values = [
    row[6]
    for row in classification_results
]

recall_values = [
    row[7]
    for row in classification_results
]

f1_values = [
    row[8]
    for row in classification_results
]


x = range(
    len(classification_names)
)

width = 0.2


plt.figure(
    figsize=(9, 5)
)

plt.bar(
    [i - 1.5 * width for i in x],
    accuracy_values,
    width,
    label="Accuracy"
)

plt.bar(
    [i - 0.5 * width for i in x],
    precision_values,
    width,
    label="Precision"
)

plt.bar(
    [i + 0.5 * width for i in x],
    recall_values,
    width,
    label="Recall"
)

plt.bar(
    [i + 1.5 * width for i in x],
    f1_values,
    width,
    label="F1"
)

plt.xticks(
    list(x),
    classification_names,
    rotation=10
)

plt.ylim(
    0,
    1
)

plt.ylabel(
    "Metric value"
)

plt.title(
    "Classification metrics on Test"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "classification_metrics.png"
    ),
    dpi=200
)

plt.close()


plt.figure(
    figsize=(8, 4)
)

plt.bar(
    classification_names,
    [
        row[4]
        for row in classification_results
    ],
    label="Train F1"
)

plt.bar(
    classification_names,
    [
        row[8]
        for row in classification_results
    ],
    width=0.5,
    label="Test F1"
)

plt.ylabel(
    "F1-score"
)

plt.title(
    "Classification F1"
)

plt.xticks(
    rotation=10
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "classification_f1.png"
    ),
    dpi=200
)

plt.close()


tn = best_classification[10]
fp = best_classification[11]
fn = best_classification[12]
tp = best_classification[13]


confusion_matrix = [
    [tn, fp],
    [fn, tp]
]


plt.figure(
    figsize=(5, 4)
)

plt.imshow(
    confusion_matrix
)

plt.xticks(
    [0, 1],
    [
        "Predicted < 8",
        "Predicted >= 8"
    ]
)

plt.yticks(
    [0, 1],
    [
        "Actual < 8",
        "Actual >= 8"
    ]
)

for i in range(2):
    for j in range(2):

        plt.text(
            j,
            i,
            confusion_matrix[i][j],
            ha="center",
            va="center"
        )


plt.title(
    "Confusion matrix"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "confusion_matrix.png"
    ),
    dpi=200
)

plt.close()


all_model_names = (
    regression_names +
    classification_names
)

all_training_times = (
    [
        row[5]
        for row in regression_results
    ]
    +
    [
        row[9]
        for row in classification_results
    ]
)


plt.figure(
    figsize=(9, 5)
)

plt.bar(
    all_model_names,
    all_training_times
)

plt.ylabel(
    "Time, seconds"
)

plt.title(
    "Model training time"
)

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_path,
        "training_time.png"
    ),
    dpi=200
)

plt.close()


print("\nFINAL RESULTS")

print(
    "Best regression model:",
    best_regression[0]
)

print(
    "RMSE:",
    round(
        best_regression[2],
        4
    )
)

print(
    "R2:",
    round(
        best_regression[4],
        4
    )
)


print(
    "Best classification model:",
    best_classification[0]
)

print(
    "Accuracy:",
    round(
        best_classification[5],
        4
    )
)

print(
    "Precision:",
    round(
        best_classification[6],
        4
    )
)

print(
    "Recall:",
    round(
        best_classification[7],
        4
    )
)

print(
    "F1:",
    round(
        best_classification[8],
        4
    )
)


print(
    "\nGraphs saved to:",
    output_path
)


train_df.unpersist()
test_df.unpersist()
data_df.unpersist()

spark.stop()