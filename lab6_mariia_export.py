import csv
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from extract_title_basics import extract_title_basics


DATA_DIR = Path(r"C:\LPNU\4 course\OABD\dataset")
EXPORT_DIR = Path(__file__).resolve().parent / "lab6_mariia_results"


def by_genre(df):
    return (
        df.filter(F.col("genres").isNotNull())
        .withColumn("genre", F.explode(F.split("genres", ",")))
    )


def business_queries(movies, ratings):
    runtime_issue = (
        F.col("runtimeMinutes").isNull()
        | (F.col("runtimeMinutes") <= 0)
    )

    genre_issue = (
        F.col("genres").isNull()
        | (F.length(F.trim(F.col("genres"))) == 0)
    )

    q1 = (
        movies.filter(
            F.col("startYear").between(2016, 2025)
            & (runtime_issue | genre_issue)
        )
        .withColumn(
            "issue_count",
            F.when(runtime_issue, 1).otherwise(0)
            + F.when(genre_issue, 1).otherwise(0)
        )
        .withColumn(
            "issues",
            F.concat_ws(
                ", ",
                F.when(
                    F.col("runtimeMinutes").isNull(),
                    F.lit("no_runtime")
                ),
                F.when(
                    F.col("runtimeMinutes") <= 0,
                    F.lit("runtime_le_0")
                ),
                F.when(genre_issue, F.lit("no_genres"))
            )
        )
        .select(
            "tconst", "primaryTitle", "startYear",
            "issue_count", "issues"
        )
        .orderBy(
            F.desc("issue_count"),
            F.desc("startYear"),
            "tconst"
        )
        .limit(20)
    )

    recent = movies.filter(
        F.col("startYear").between(2016, 2025)
    )


    q2 = (
        by_genre(recent)
        .groupBy("genre")
        .agg(
            F.countDistinct("tconst").alias("movie_count")
        )
        .orderBy(F.desc("movie_count"), "genre")
    )

    yearly = (
        movies.filter(
            F.col("startYear").between(2015, 2025)
        )
        .groupBy("startYear")
        .agg(
            F.countDistinct("tconst").alias("movie_count")
        )
    )

    year_window = Window.orderBy("startYear")


    q3 = (
        yearly
        .withColumn(
            "previous_year",
            F.lag("startYear").over(year_window)
        )
        .withColumn(
            "previous_count",
            F.lag("movie_count").over(year_window)
        )
        .withColumn(
            "change_pct",
            F.when(
                (
                    F.col("startYear")
                    == F.col("previous_year") + 1
                )
                & (F.col("previous_count") > 0),
                F.round(
                    (
                        F.col("movie_count")
                        - F.col("previous_count")
                    )
                    / F.col("previous_count") * 100,
                    2
                )
            )
        )
        .filter(
            F.col("startYear").between(2016, 2025)
        )
        .select(
            "startYear", "movie_count",
            "previous_count", "change_pct"
        )
        .orderBy("startYear")
    )


    q4 = (
        movies.filter(
            F.col("startYear").between(1960, 1999)
        )
        .join(ratings, on="tconst", how="inner")
        .filter(
            (F.col("averageRating") >= 8.0)
            & (F.col("numVotes") >= 10000)
        )
        .select(
            "tconst", "primaryTitle", "startYear",
            "averageRating", "numVotes"
        )
        .orderBy(
            F.desc("averageRating"),
            F.desc("numVotes"),
            "tconst"
        )
        .limit(20)
    )

    rated_recent = (
        recent.join(
            ratings, on="tconst", how="inner"
        )
        .filter(
            (F.col("averageRating") >= 7.0)
            & (F.col("numVotes") >= 10000)
        )
    )


    q5 = (
        by_genre(rated_recent)
        .groupBy("genre")
        .agg(
            F.countDistinct("tconst").alias("movie_count"),
            F.round(
                F.avg("averageRating"), 2
            ).alias("mean_rating")
        )
        .orderBy(F.desc("movie_count"), "genre")
    )

    short_candidates = (
        movies.filter(
            F.col("startYear").between(2020, 2025)
            & F.col("runtimeMinutes").between(60, 100)
        )
        .join(ratings, on="tconst", how="inner")
        .filter(
            (F.col("averageRating") >= 7.0)
            & (F.col("numVotes") >= 10000)
        )
    )

    genre_window = Window.partitionBy("genre").orderBy(
        F.desc("averageRating"),
        F.desc("numVotes"),
        "tconst"
    )


    q6 = (
        by_genre(short_candidates)
        .filter(
            F.col("genre").isin(
                "Action", "Animation", "Comedy", "Drama"
            )
        )
        .withColumn(
            "position",
            F.row_number().over(genre_window)
        )
        .filter(F.col("position") <= 3)
        .select(
            "genre", "position", "primaryTitle", "startYear",
            "runtimeMinutes", "averageRating", "numVotes"
        )
        .orderBy("genre", "position")
    )

    return [
        ("Картки фільмів для перевірки метаданих", q1),
        ("Кількість фільмів за жанрами", q2),
        ("Динаміка кількості фільмів за роками", q3),
        ("Фільми для ретроспективних показів", q4),
        ("Добре оцінені фільми за жанрами", q5),
        ("Топ-3 фільмів у кожному вибраному жанрі", q6),
    ]


def validate_exported_csv(path, columns, expected_rows):
    with path.open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        reader = csv.reader(stream, strict=True)

        if next(reader, None) != columns:
            raise ValueError(
                f"Incorrect header: {path.name}"
            )

        actual_rows = 0

        for number, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise ValueError(
                    f"Incorrect field count in "
                    f"{path.name}, record {number}"
                )

            actual_rows += 1

    if actual_rows != expected_rows:
        raise ValueError(
            f"Row count mismatch: "
            f"{expected_rows} != {actual_rows}"
        )

    return actual_rows


def export_answer(df, filename, sort_columns):
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    prepared = (
        df.coalesce(1)
        .sortWithinPartitions(*sort_columns)
        .cache()
    )

    try:
        expected_rows = prepared.count()

        # Записуємо готовий результат стандартними засобами Python.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix="_csv_",
            suffix=".tmp",
            dir=EXPORT_DIR,
            delete=False
        ) as stream:
            temporary_path = Path(stream.name)

            writer = csv.writer(stream)
            writer.writerow(prepared.columns)

            for row in prepared.toLocalIterator():
                writer.writerow([
                    r"\N" if value is None else value
                    for value in row
                ])

        rows = validate_exported_csv(
            temporary_path,
            prepared.columns,
            expected_rows
        )

        destination = EXPORT_DIR / filename
        temporary_path.replace(destination)

        return filename, rows, len(prepared.columns)

    finally:
        prepared.unpersist()

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def export_answers(answers):
    sort_orders = [
        [
            F.desc("issue_count"),
            F.desc("startYear"),
            F.asc("tconst"),
        ],
        [
            F.desc("movie_count"),
            F.asc("genre"),
        ],
        [
            F.asc("startYear"),
        ],
        [
            F.desc("averageRating"),
            F.desc("numVotes"),
            F.asc("tconst"),
        ],
        [
            F.desc("movie_count"),
            F.asc("genre"),
        ],
        [
            F.asc("genre"),
            F.asc("position"),
        ],
    ]

    summary = []

    for number, (title, result) in enumerate(
        answers, start=1
    ):
        filename = f"question_{number}.csv"

        print(
            f"\n=== ПИТАННЯ {number}: {title} ===",
            flush=True
        )
        print(
            f"Запис: {filename}",
            flush=True
        )

        summary.append(
            export_answer(
                result,
                filename,
                sort_orders[number - 1]
            )
        )

    print(
        "\n=== EXPORT CHECK: "
        "ALL SIX FILES PASSED ==="
    )

    for filename, rows, columns in summary:
        print(
            f"{filename}: "
            f"rows={rows}, "
            f"columns={columns}, "
            f"header=OK, UTF-8=OK"
        )

    print("\nПапка результатів:", EXPORT_DIR)


def main():
    for name in (
        "title.basics.tsv.gz",
        "title.ratings.tsv.gz"
    ):
        if not (DATA_DIR / name).is_file():
            raise FileNotFoundError(
                f"Файл не знайдено: {DATA_DIR / name}"
            )

    spark = (
        SparkSession.builder
        .appName("Lab6MariiaCsvExport")
        .master("local[1]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        basics = extract_title_basics(
            spark,
            (DATA_DIR / "title.basics.tsv.gz").as_posix()
        )

        ratings = (
            spark.read
            .schema(
                "tconst STRING, "
                "averageRating DOUBLE, "
                "numVotes INT"
            )
            .option("header", True)
            .option("sep", "\t")
            .option("nullValue", "\\N")
            .option("mode", "FAILFAST")
            .csv(
                (DATA_DIR / "title.ratings.tsv.gz").as_posix()
            )
            .cache()
        )

        movies = (
            basics.filter(
                (F.col("titleType") == "movie")
                & (F.col("isAdult") == 0)
            )
            .select(
                "tconst",
                "primaryTitle",
                "startYear",
                "runtimeMinutes",
                "genres"
            )
            .cache()
        )

        answers = business_queries(movies, ratings)
        export_answers(answers)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()