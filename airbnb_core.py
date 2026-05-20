from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetConfig:
    city: str
    file_name: str
    scrape_note: str


DATASETS: tuple[DatasetConfig, ...] = (
    DatasetConfig(
        city="Antwerp",
        file_name="listim.csv",
        scrape_note="Inside Airbnb, city scrape, 2025-09-28",
    ),
    DatasetConfig(
        city="Barcelona",
        file_name="resum.csv",
        scrape_note="Inside Airbnb, city scrape, 2025-12-14/2025-12-15",
    ),
)


SOURCE_URLS = {
    "Inside Airbnb - Get the Data": "https://insideairbnb.com/get-the-data/",
    "Inside Airbnb - Data Dictionary": "https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/edit",
}


CORE_COLUMNS = {
    "id",
    "last_scraped",
    "source",
    "name",
    "host_since",
    "host_response_rate",
    "host_acceptance_rate",
    "host_is_superhost",
    "host_listings_count",
    "host_total_listings_count",
    "host_identity_verified",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "latitude",
    "longitude",
    "property_type",
    "room_type",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "amenities",
    "price",
    "minimum_nights",
    "maximum_nights",
    "availability_30",
    "availability_60",
    "availability_90",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "estimated_occupancy_l365d",
    "estimated_revenue_l365d",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "instant_bookable",
    "calculated_host_listings_count",
    "reviews_per_month",
}


COMMON_MODEL_FEATURES = [
    "accommodates",
    "bathrooms_filled",
    "bedrooms_filled",
    "beds_filled",
    "minimum_nights",
    "availability_365",
    "number_of_reviews",
    "reviews_per_month_filled",
    "review_scores_rating_filled",
    "amenities_count",
    "host_response_rate_pct_filled",
    "host_acceptance_rate_pct_filled",
    "host_is_superhost_code",
    "instant_bookable_code",
    "distance_to_center_km",
]


LOGISTIC_FEATURES = [
    feature for feature in COMMON_MODEL_FEATURES if feature != "review_scores_rating_filled"
]


def _read_one_dataset(config: DatasetConfig) -> pd.DataFrame:
    path = PROJECT_DIR / config.file_name
    df = pd.read_csv(
        path,
        usecols=lambda column: column in CORE_COLUMNS,
        low_memory=False,
    )
    df["city"] = config.city
    df["source_file"] = config.file_name
    df["source_note"] = config.scrape_note
    return df


def load_raw_data() -> pd.DataFrame:
    frames = [_read_one_dataset(config) for config in DATASETS]
    return pd.concat(frames, ignore_index=True, sort=False)


def parse_money(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace("", pd.NA)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def parse_percent(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype("string")
        .str.replace("%", "", regex=False)
        .replace({"": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def bool_code(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.lower()
        .map({"t": 1, "true": 1, "1": 1, "f": 0, "false": 0, "0": 0})
        .astype("float")
    )


def _safe_amenities(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(item).lower() for item in parsed]
    except (ValueError, SyntaxError):
        pass
    return [item.strip().lower() for item in text.strip("[]").split(",") if item.strip()]


def add_amenity_features(df: pd.DataFrame) -> pd.DataFrame:
    amenities = df["amenities"].apply(_safe_amenities)
    df["amenities_count"] = amenities.apply(len)

    checks = {
        "has_wifi": ("wifi", "wireless internet"),
        "has_kitchen": ("kitchen",),
        "has_air_conditioning": ("air conditioning", "ac ", "ac -"),
        "has_parking": ("parking",),
        "allows_pets": ("pets allowed", "pet"),
    }
    for column, keywords in checks.items():
        df[column] = amenities.apply(
            lambda values, keys=keywords: int(any(any(key in item for key in keys) for item in values))
        )
    return df


def fill_by_groups(df: pd.DataFrame, column: str, groups: Iterable[str]) -> pd.Series:
    output = pd.to_numeric(df[column], errors="coerce")
    for group in groups:
        output = output.fillna(df.groupby(group)[column].transform("median"))
    return output.fillna(output.median())


def add_group_features(df: pd.DataFrame) -> pd.DataFrame:
    df["neighbourhood"] = df["neighbourhood_cleansed"].fillna("Unknown")
    df["district"] = df["neighbourhood_group_cleansed"].fillna("No district")

    df["city_listing_count"] = df.groupby("city")["id"].transform("count")
    df["neighbourhood_listing_count"] = df.groupby(["city", "neighbourhood"])["id"].transform("count")
    df["room_type_city_count"] = df.groupby(["city", "room_type"])["id"].transform("count")
    df["rating_vs_city_mean"] = (
        df["review_scores_rating_filled"] - df.groupby("city")["review_scores_rating_filled"].transform("mean")
    )
    df["availability_vs_city_mean"] = (
        df["availability_365"] - df.groupby("city")["availability_365"].transform("mean")
    )

    priced = df["price_night"].notna()
    neighbourhood_price = df.loc[priced].groupby(["city", "neighbourhood"])["price_night"].transform("median")
    df.loc[priced, "price_vs_neighbourhood_median"] = df.loc[priced, "price_night"] - neighbourhood_price
    return df


def add_outlier_features(df: pd.DataFrame) -> pd.DataFrame:
    df["price_outlier_iqr"] = False
    df["price_winsorized"] = df["price_night"]
    df["price_lower_iqr"] = np.nan
    df["price_upper_iqr"] = np.nan

    for city, city_df in df.groupby("city"):
        prices = city_df["price_night"].dropna()
        if len(prices) < 10:
            continue
        q1, q3 = prices.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = max(0, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        idx = city_df.index
        df.loc[idx, "price_lower_iqr"] = lower
        df.loc[idx, "price_upper_iqr"] = upper
        df.loc[idx, "price_outlier_iqr"] = df.loc[idx, "price_night"].notna() & (
            (df.loc[idx, "price_night"] < lower) | (df.loc[idx, "price_night"] > upper)
        )
        df.loc[idx, "price_winsorized"] = df.loc[idx, "price_night"].clip(lower, upper)
    return df


def make_geodataframe(df: pd.DataFrame):
    import geopandas as gpd

    geo_input = df.dropna(subset=["latitude", "longitude"]).copy()
    return gpd.GeoDataFrame(
        geo_input,
        geometry=gpd.points_from_xy(geo_input["longitude"], geo_input["latitude"]),
        crs="EPSG:4326",
    )


def add_distance_to_center(df: pd.DataFrame) -> pd.DataFrame:
    gdf = make_geodataframe(df[["id", "city", "latitude", "longitude"]])
    projected = gdf.to_crs(3857)
    centers = projected.groupby("city")["geometry"].apply(lambda geometry: geometry.unary_union.centroid)
    center_by_city = centers.to_dict()
    projected["distance_to_center_km"] = projected.apply(
        lambda row: row.geometry.distance(center_by_city[row["city"]]) / 1000,
        axis=1,
    )
    return df.merge(projected[["id", "distance_to_center_km"]], on="id", how="left")


def prepare_data() -> pd.DataFrame:
    df = load_raw_data()

    for column in [
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "maximum_nights",
        "availability_365",
        "number_of_reviews",
        "reviews_per_month",
        "estimated_occupancy_l365d",
        "estimated_revenue_l365d",
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
        "calculated_host_listings_count",
    ]:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["listing_id"] = df["id"]
    df["price_night"] = parse_money(df["price"])
    df["revenue_per_occupied_night"] = (
        df["estimated_revenue_l365d"].where(df["estimated_occupancy_l365d"].gt(0))
        / df["estimated_occupancy_l365d"].where(df["estimated_occupancy_l365d"].gt(0))
    )
    df["host_response_rate_pct"] = parse_percent(df["host_response_rate"])
    df["host_acceptance_rate_pct"] = parse_percent(df["host_acceptance_rate"])
    df["host_is_superhost_code"] = bool_code(df["host_is_superhost"]).fillna(0)
    df["instant_bookable_code"] = bool_code(df["instant_bookable"]).fillna(0)
    df["host_identity_verified_code"] = bool_code(df["host_identity_verified"]).fillna(0)

    df = add_amenity_features(df)
    for column in [
        "bathrooms",
        "bedrooms",
        "beds",
        "reviews_per_month",
        "review_scores_rating",
        "host_response_rate_pct",
        "host_acceptance_rate_pct",
    ]:
        df[f"{column}_filled"] = fill_by_groups(df, column, ["city", "room_type"])

    df = add_distance_to_center(df)
    df["distance_to_center_km"] = df["distance_to_center_km"].fillna(df["distance_to_center_km"].median())
    df = add_outlier_features(df)
    df = add_group_features(df)

    df["rating_segment"] = pd.cut(
        df["review_scores_rating_filled"],
        bins=[0, 4.3, 4.7, 4.9, 5.01],
        labels=["Sub 4.3", "4.3-4.7", "4.7-4.9", "4.9-5.0"],
        include_lowest=True,
    )
    df["has_price"] = df["price_night"].notna()
    return df


def missing_value_table(df: pd.DataFrame) -> pd.DataFrame:
    table = (
        df.isna()
        .agg(["sum", "mean"])
        .T.rename(columns={"sum": "Valori lipsa", "mean": "Pondere lipsa"})
        .sort_values("Pondere lipsa", ascending=False)
    )
    table["Pondere lipsa"] = (table["Pondere lipsa"] * 100).round(2)
    return table.reset_index(names="Coloana")


def city_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("city")
        .agg(
            listings=("id", "count"),
            neighbourhoods=("neighbourhood", "nunique"),
            avg_rating=("review_scores_rating", "mean"),
            median_availability=("availability_365", "median"),
            listings_with_price=("price_night", "count"),
            median_price=("price_night", "median"),
            median_distance_km=("distance_to_center_km", "median"),
        )
        .round(2)
        .reset_index()
    )


def neighbourhood_summary(df: pd.DataFrame, min_listings: int = 20) -> pd.DataFrame:
    grouped = (
        df.groupby(["city", "neighbourhood"])
        .agg(
            listings=("id", "count"),
            median_price=("price_night", "median"),
            avg_rating=("review_scores_rating", "mean"),
            avg_availability=("availability_365", "mean"),
            superhost_rate=("host_is_superhost_code", "mean"),
            instant_bookable_rate=("instant_bookable_code", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["listings"] >= min_listings].copy()
    rate_columns = ["superhost_rate", "instant_bookable_rate"]
    grouped[rate_columns] = (grouped[rate_columns] * 100).round(1)
    return grouped.round(2).sort_values(["city", "listings"], ascending=[True, False])


def room_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["city", "room_type"])
        .agg(
            listings=("id", "count"),
            avg_rating=("review_scores_rating", "mean"),
            median_price=("price_night", "median"),
            avg_availability=("availability_365", "mean"),
            median_min_nights=("minimum_nights", "median"),
            avg_amenities=("amenities_count", "mean"),
        )
        .round(2)
        .reset_index()
    )
    return summary.sort_values(["city", "listings"], ascending=[True, False])


def correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "price_night",
        "review_scores_rating",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "availability_365",
        "number_of_reviews",
        "amenities_count",
        "distance_to_center_km",
    ]
    available = [column for column in columns if column in df]
    return df[available].corr(numeric_only=True).round(3)


def cluster_listings(df: pd.DataFrame, n_clusters: int = 4, random_state: int = 42):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    model_df = df.dropna(subset=COMMON_MODEL_FEATURES).copy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(model_df[COMMON_MODEL_FEATURES])
    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    model_df["cluster"] = model.fit_predict(x_scaled)
    score = silhouette_score(x_scaled, model_df["cluster"]) if n_clusters > 1 else np.nan

    profile = (
        model_df.groupby("cluster")
        .agg(
            listings=("id", "count"),
            avg_rating=("review_scores_rating", "mean"),
            avg_availability=("availability_365", "mean"),
            avg_accommodates=("accommodates", "mean"),
            avg_amenities=("amenities_count", "mean"),
            median_distance_km=("distance_to_center_km", "median"),
            superhost_rate=("host_is_superhost_code", "mean"),
            instant_bookable_rate=("instant_bookable_code", "mean"),
        )
        .round(3)
        .reset_index()
    )
    profile[["superhost_rate", "instant_bookable_rate"]] = (
        profile[["superhost_rate", "instant_bookable_rate"]] * 100
    ).round(1)
    return model_df, profile, float(score)


def logistic_high_rating(df: pd.DataFrame, random_state: int = 42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    model_df = df[df["review_scores_rating"].notna() & df["number_of_reviews"].gt(0)].copy()
    model_df["high_rating"] = (model_df["review_scores_rating"] >= 4.8).astype(int)
    feature_df = model_df[LOGISTIC_FEATURES + ["city", "room_type"]].copy()
    feature_df = pd.get_dummies(feature_df, columns=["city", "room_type"], drop_first=True)
    feature_df = feature_df.fillna(feature_df.median(numeric_only=True))

    y = model_df["high_rating"]
    x_train, x_test, y_train, y_test = train_test_split(
        feature_df,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
    model.fit(x_train_scaled, y_train)
    predictions = model.predict(x_test_scaled)
    probabilities = model.predict_proba(x_test_scaled)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_rate": float(y.mean()),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    coefficients = (
        pd.DataFrame({"feature": feature_df.columns, "coeficient": model.coef_[0]})
        .assign(abs_coef=lambda data: data["coeficient"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
        .head(12)
    )
    return metrics, coefficients


def ols_price_model(df: pd.DataFrame):
    import statsmodels.formula.api as smf

    model_df = df[df["price_winsorized"].notna() & df["price_winsorized"].gt(0)].copy()
    model_df = model_df[
        [
            "price_winsorized",
            "accommodates",
            "bathrooms_filled",
            "bedrooms_filled",
            "beds_filled",
            "availability_365",
            "number_of_reviews",
            "review_scores_rating_filled",
            "amenities_count",
            "host_is_superhost_code",
            "instant_bookable_code",
            "distance_to_center_km",
            "room_type",
        ]
    ].dropna()
    model_df["log_price"] = np.log1p(model_df["price_winsorized"])
    formula = (
        "log_price ~ accommodates + bathrooms_filled + bedrooms_filled + beds_filled + "
        "availability_365 + number_of_reviews + review_scores_rating_filled + amenities_count + "
        "host_is_superhost_code + instant_bookable_code + distance_to_center_km + C(room_type)"
    )
    result = smf.ols(formula=formula, data=model_df).fit(cov_type="HC3")
    coef = (
        pd.DataFrame(
            {
                "variabila": result.params.index,
                "coeficient": result.params.values,
                "p_value": result.pvalues.values,
            }
        )
        .assign(impact_pct=lambda data: (np.exp(data["coeficient"]) - 1) * 100)
        .round({"coeficient": 4, "p_value": 4, "impact_pct": 2})
    )
    return result, coef, model_df


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("city")
        .agg(
            rows=("id", "count"),
            listings_with_price=("price_night", "count"),
            price_outliers=("price_outlier_iqr", "sum"),
            median_price=("price_night", "median"),
            upper_iqr=("price_upper_iqr", "median"),
        )
        .round(2)
        .reset_index()
    )


def encoded_scaled_sample(df: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    from sklearn.preprocessing import StandardScaler

    columns = ["accommodates", "availability_365", "number_of_reviews", "amenities_count"]
    sample = df[["city", "room_type", "host_is_superhost_code", "instant_bookable_code"] + columns].head(n).copy()
    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(sample[columns]),
        columns=[f"{column}_scaled" for column in columns],
        index=sample.index,
    ).round(3)
    return pd.concat([sample.reset_index(drop=True), scaled.reset_index(drop=True)], axis=1)
