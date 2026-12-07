"""Export the six Lab 4 IMDb answers as individual UTF-8 CSV files."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pyspark import StorageLevel
from pyspark.sql import Observation, SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType
from pyspark.sql.window import Window

from lab3_anastasiia_name_basics_extraction import load_name_basics
from lab4_anastasiia_name_basics_transformation import read_imdb, separate_directors, separate_professions


ROOT = Path(__file__).resolve().parent
FILENAMES = ("name.basics.tsv.gz", "title.basics.tsv.gz", "title.crew.tsv.gz", "title.ratings.tsv.gz")
QUESTIONS = (
    "Directors born after 1990",
    "People who lived more than 90 years",
    "Most common professions",
    "Top 20 directors by films released since 2000",
    "Three earliest-born people per profession (1900-2000)",
    "Top three directors by rating per genre (at least five rated films)",
)


def default_dataset_dir():
    # Look beside the repository and beside its parent when using a nested Git worktree.
    candidates = [parent / "datasets" / "imdb" for parent in (ROOT.parent, ROOT.parent.parent)]
    return next((path for path in candidates if all((path / name).is_file() for name in FILENAMES)), candidates[0])


def answers(spark, dataset_dir):
    """Yield the Lab 4 query results and their display ordering."""
    names = load_name_basics(spark, dataset_dir / FILENAMES[0]).drop("knownForTitles")
    names.persist(StorageLevel.DISK_ONLY)
    titles_schema = StructType([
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
    crew_schema = StructType([
        StructField("tconst", StringType(), True),
        StructField("directors", StringType(), True),
        StructField("writers", StringType(), True)
    ])
    ratings_schema = StructType([
        StructField("tconst", StringType(), True),
        StructField("averageRating", DoubleType(), True),
        StructField("numVotes", IntegerType(), True)
    ])

    titles = read_imdb(spark, dataset_dir / "title.basics.tsv.gz", titles_schema)
    crew = read_imdb(spark, dataset_dir / "title.crew.tsv.gz", crew_schema)
    ratings = read_imdb(spark, dataset_dir / "title.ratings.tsv.gz", ratings_schema)

    q1 = (
        names
        .filter((F.col("birthYear") > 1990) & F.array_contains(F.split(F.col("primaryProfession"), ","), "director"))
        .select("nconst", "primaryName", "birthYear", "primaryProfession")
    )
    yield q1, ("birthYear", "primaryName", "nconst")

    q2 = (
        names
        .filter(
            (F.col("birthYear") > 0)
            & (F.col("deathYear") > 0)
            & (F.col("deathYear") >= F.col("birthYear"))
            & ((F.col("deathYear") - F.col("birthYear")) > 90)
        )
        .withColumn("ageYearsApprox", F.col("deathYear") - F.col("birthYear"))
        .select("nconst", "primaryName", "birthYear", "deathYear", "ageYearsApprox")
    )
    yield q2, (F.desc("ageYearsApprox"), "primaryName", "nconst")

    q3 = (
        separate_professions(names)
        .groupBy("profession")
        .agg(F.countDistinct("nconst").alias("peopleCount"))
    )
    yield q3, (F.desc("peopleCount"), "profession")

    directors = separate_directors(crew).persist(StorageLevel.DISK_ONLY)
    movies_since_2000 = (
        titles
        .filter((F.col("titleType") == "movie") & (F.col("startYear") >= 2000))
        .select("tconst")
    )
    q4_counts = (
        directors
        .join(movies_since_2000, "tconst", "inner")
        .groupBy("nconst")
        .agg(F.countDistinct("tconst").alias("movieCount"))
    )
    q4 = (
        q4_counts
        .join(names.select("nconst", "primaryName"), "nconst", "inner")
        .select("nconst", "primaryName", "movieCount")
        .orderBy(F.desc("movieCount"), "primaryName", "nconst")
        .limit(20)
    )
    yield q4, (F.desc("movieCount"), "primaryName", "nconst")

    q5_people = (
        separate_professions(names)
        .filter(F.col("birthYear").between(1900, 2000))
        .select("profession", "nconst", "primaryName", "birthYear")
    )
    q5_window = Window.partitionBy("profession").orderBy(F.asc("birthYear"), F.asc("nconst"))
    q5 = (
        q5_people
        .withColumn("rank", F.row_number().over(q5_window))
        .filter(F.col("rank") <= 3)
    )
    yield q5, ("profession", "rank")

    movie_genres = (
        titles
        .filter((F.col("titleType") == "movie") & F.col("genres").isNotNull())
        .select("tconst", F.explode(F.split(F.col("genres"), ",")).alias("genre"))
        .filter(F.col("genre") != "")
    )
    rated_movies = (
        movie_genres
        .join(ratings.select("tconst", "averageRating"), "tconst", "inner")
        .filter(F.col("averageRating").isNotNull())
    )
    director_ratings = (
        directors
        .join(rated_movies, "tconst", "inner")
        .groupBy("genre", "nconst")
        .agg(
            F.countDistinct("tconst").alias("ratedMovieCount"),
            F.round(F.avg("averageRating"), 3).alias("meanRating")
        )
        .filter(F.col("ratedMovieCount") >= 5)
    )
    q6_window = Window.partitionBy("genre").orderBy(
        F.desc("meanRating"), F.desc("ratedMovieCount"), F.asc("nconst")
    )
    q6 = (
        director_ratings
        .withColumn("rank", F.row_number().over(q6_window))
        .filter(F.col("rank") <= 3)
        .join(names.select("nconst", "primaryName"), "nconst", "inner")
        .select("genre", "rank", "nconst", "primaryName", "ratedMovieCount", "meanRating")
    )
    yield q6, ("genre", "rank")

    names.unpersist()
    directors.unpersist()


def write_csv(frame, order, number, staging):
    filename = f"question_{number}.csv"
    spark_dir = staging / f"question_{number}_spark"
    observation = Observation(f"question_{number}")
    (
        frame.coalesce(1).sortWithinPartitions(*order)
        .observe(observation, F.count(F.lit(1)).alias("records"))
        .write.option("ignoreLeadingWhiteSpace", False).option("ignoreTrailingWhiteSpace", False)
        .option("header", True).option("encoding", "UTF-8").option("escape", '"')
        .option("maxRecordsPerFile", 0).csv(str(spark_dir))
    )
    parts = list(spark_dir.glob("part-*.csv"))
    if len(parts) != 1:
        raise RuntimeError(f"{filename}: expected one Spark CSV part, found {len(parts)}")
    destination = staging / filename
    parts[0].replace(destination)
    # Stream through the file using a CSV parser, which also handles quoted newlines.
    with destination.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, strict=True)
        if next(rows, None) != frame.columns:
            raise RuntimeError(f"{filename}: unexpected CSV header")
        count = 0
        for count, row in enumerate(rows, start=1):
            if len(row) != len(frame.columns):
                raise RuntimeError(f"{filename}: invalid CSV record {count}")
    if count != observation.get["records"] or (number == 4 and count != 20):
        raise RuntimeError(f"{filename}: unexpected record count {count}")
    return filename, count


def export(spark, dataset_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lab6-", dir=output_dir) as temporary:
        staging = Path(temporary)
        results = []
        for number, (frame, order) in enumerate(answers(spark, dataset_dir), start=1):
            print(f"Exporting question {number}: {QUESTIONS[number - 1]}", flush=True)
            results.append(write_csv(frame, order, number, staging))
        # Publish the six final names after all parts have passed validation.
        for filename, _ in results:
            (staging / filename).replace(output_dir / filename)
    print(f"\n{'File':<18} {'Records':>10}  {'Status':<9} Business question")
    for (filename, count), question in zip(results, QUESTIONS):
        print(f"{filename:<18} {count:>10,}  {'OK':<9} {question}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=default_dataset_dir())
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.resolve()
    missing = [str(dataset_dir / name) for name in FILENAMES if not (dataset_dir / name).is_file()]
    if missing:
        parser.error("Missing IMDb files: " + ", ".join(missing))
    hadoop_home = os.environ.get("HADOOP_HOME")
    if os.name == "nt" and hadoop_home:
        hadoop_bin = Path(hadoop_home) / "bin"
        if (hadoop_bin / "hadoop.dll").is_file():
            # The Spark JVM locates Windows Hadoop native libraries through PATH.
            os.environ["PATH"] = str(hadoop_bin) + os.pathsep + os.environ.get("PATH", "")
    spark = (
        SparkSession.builder.appName("IMDbLab6Anastasiia").master(args.master)
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        export(spark, dataset_dir, ROOT / "lab6_results")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
