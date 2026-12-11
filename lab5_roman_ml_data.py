from pyspark.sql.functions import (
    col, split, size, when, explode, arrays_overlap, array_contains, avg, count, log1p
)

from lab2_roman_crew import read_crew
from lab2_yana_ratings import read_ratings


GENRES = ["Drama", "Comedy", "Documentary", "Horror", "Action",
          "Thriller", "Romance", "Crime", "Animation"]

FEATURES = ["directorsCount", "writersCount", "directorIsWriter",
            "directorMovies", "writerMovies", "startYear", "runtimeMinutes",
            "logVotes"] + ["genre_" + genre for genre in GENRES]


def read_basics(spark, file_path):
    return spark.read \
        .option("header", True) \
        .option("sep", "\t") \
        .option("nullValue", "\\N") \
        .option("quote", "") \
        .csv(file_path) \
        .select(
            "tconst",
            "titleType",
            col("startYear").cast("int").alias("startYear"),
            col("runtimeMinutes").cast("double").alias("runtimeMinutes"),
            split(col("genres"), ",").alias("genresList")
        )


def people_experience(crew_df, movies_df, column, alias):
    # Average number of movies made by the people in the column (directors or writers)
    people_df = crew_df.filter(
        col(column).isNotNull()
    ).select(
        "tconst",
        explode(split(col(column), ",")).alias("person")
    ).join(
        movies_df.select("tconst"),
        on="tconst",
        how="inner"
    )

    movies_per_person = people_df.groupBy("person").agg(
        count("*").alias("personMovies")
    )

    return people_df.join(
        movies_per_person,
        on="person",
        how="inner"
    ).groupBy("tconst").agg(
        avg("personMovies").alias(alias)
    )


def prepare_ml_data(spark, dataset_path):
    crew_df = read_crew(spark, dataset_path + "/title.crew.tsv.gz")
    ratings_df = read_ratings(spark, dataset_path + "/title.ratings.tsv.gz")
    basics_df = read_basics(spark, dataset_path + "/title.basics.tsv.gz")

    movies_df = basics_df.filter(col("titleType") == "movie")

    director_experience = people_experience(crew_df, movies_df, "directors", "directorMovies")
    writer_experience = people_experience(crew_df, movies_df, "writers", "writerMovies")

    data = movies_df.join(
        ratings_df, on="tconst", how="inner"
    ).join(
        crew_df, on="tconst", how="inner"
    ).filter(
        col("directors").isNotNull() &
        (col("numVotes") >= 100) &
        col("startYear").between(1950, 2025)
    ).withColumn(
        "directorsCount", size(split(col("directors"), ","))
    ).withColumn(
        "writersCount",
        when(col("writers").isNull(), 0).otherwise(size(split(col("writers"), ",")))
    ).withColumn(
        "directorIsWriter",
        when(
            col("writers").isNotNull() &
            arrays_overlap(split(col("directors"), ","), split(col("writers"), ",")),
            1
        ).otherwise(0)
    ).withColumn(
        # Unrealistic runtimes are treated as missing and filled in by Imputer
        "runtimeMinutes",
        when(col("runtimeMinutes").between(40, 300), col("runtimeMinutes"))
    ).withColumn(
        "logVotes", log1p(col("numVotes"))
    ).withColumn(
        "highRating", when(col("averageRating") >= 7.0, 1.0).otherwise(0.0)
    )

    for genre in GENRES:
        data = data.withColumn(
            "genre_" + genre,
            when(array_contains(col("genresList"), genre), 1).otherwise(0)
        )

    data = data.join(
        director_experience, on="tconst", how="left"
    ).join(
        writer_experience, on="tconst", how="left"
    ).fillna(
        0, subset=["writerMovies"]
    )

    return data.select(
        ["tconst", "averageRating", "highRating"] + FEATURES
    )
