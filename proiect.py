import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from airbnb_core import (
    DATASETS,
    SOURCE_URLS,
    city_summary,
    cluster_listings,
    correlation_table,
    encoded_scaled_sample,
    logistic_high_rating,
    make_geodataframe,
    missing_value_table,
    neighbourhood_summary,
    ols_price_model,
    outlier_summary,
    prepare_data,
    room_type_summary,
)


st.set_page_config(page_title="Analiza Airbnb", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem;}
    h1, h2, h3 {letter-spacing: 0;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 8px;
        padding: 12px 14px;
        background: rgba(148, 163, 184, 0.08);
    }
    .small-note {
        color: #52616b;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Se incarca si se preproceseaza datele Airbnb...")
def get_data() -> pd.DataFrame:
    return prepare_data()


@st.cache_data(show_spinner=False)
def cached_cluster(data: pd.DataFrame, n_clusters: int):
    return cluster_listings(data, n_clusters=n_clusters)


@st.cache_data(show_spinner=False)
def cached_logistic(data: pd.DataFrame):
    return logistic_high_rating(data)


@st.cache_data(show_spinner=False)
def cached_ols(data: pd.DataFrame):
    result, coef, model_df = ols_price_model(data)
    fitted = model_df.assign(predicted=result.predict(model_df))
    return {
        "nobs": int(result.nobs),
        "r2": float(result.rsquared),
        "adj_r2": float(result.rsquared_adj),
        "aic": float(result.aic),
        "coef": coef,
        "fitted": fitted[["log_price", "predicted", "room_type"]].copy(),
    }


def format_number(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "n/a"
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", " ")
    return f"{value:,.{digits}f}".replace(",", " ")


def altair_bar(data: pd.DataFrame, x: str, y: str, color: str, tooltip: list[str]):
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(x, sort="-y"),
            y=alt.Y(y),
            color=alt.Color(color, scale=alt.Scale(scheme="tableau10")),
            tooltip=tooltip,
        )
        .properties(height=360)
    )


df = get_data()

st.sidebar.title("Analiza Airbnb")
section = st.sidebar.radio(
    "Sectiune",
    [
        "Dashboard",
        "Preprocesare",
        "Statistici si agregari",
        "Grafice si geopandas",
        "Scikit-learn",
        "Statsmodels",
        "Export si concluzii",
    ],
)

st.sidebar.divider()
selected_cities = st.sidebar.multiselect(
    "Orase",
    options=sorted(df["city"].unique()),
    default=sorted(df["city"].unique()),
)
selected_rooms = st.sidebar.multiselect(
    "Tip camera",
    options=sorted(df["room_type"].dropna().unique()),
    default=sorted(df["room_type"].dropna().unique()),
)
min_reviews = st.sidebar.slider("Minimum review-uri", 0, int(df["number_of_reviews"].max()), 0, step=5)

filtered = df[
    df["city"].isin(selected_cities)
    & df["room_type"].isin(selected_rooms)
    & df["number_of_reviews"].ge(min_reviews)
].copy()

if filtered.empty:
    st.warning("Nu exista inregistrari pentru filtrele selectate.")
    st.stop()


st.title("Analiza Turismului si a Facilitatilor - Airbnb Data")
st.caption("Seturi de date reale din proiect: listim.csv si resum.csv, compatibile cu structura Inside Airbnb.")


if section == "Dashboard":
    summary = city_summary(filtered)
    total_listings = len(filtered)
    avg_rating = filtered["review_scores_rating"].mean()
    price_rows = filtered["price_night"].notna().sum()
    median_availability = filtered["availability_365"].median()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Anunturi", format_number(total_listings))
    col2.metric("Orase", format_number(filtered["city"].nunique()))
    col3.metric("Rating mediu", format_number(avg_rating, 2))
    col4.metric("Disponibilitate mediana", format_number(median_availability))

    st.subheader("Surse si acoperire")
    st.dataframe(summary, width="stretch", hide_index=True)

    source_rows = pd.DataFrame(
        [
            {
                "Oras": item.city,
                "Fisier": item.file_name,
                "Observatie": item.scrape_note,
            }
            for item in DATASETS
        ]
    )
    st.dataframe(source_rows, width="stretch", hide_index=True)
    st.markdown(
        f"""
        <div class="small-note">
        Sursa web folosita pentru documentarea dataseturilor: 
        <a href="{SOURCE_URLS['Inside Airbnb - Get the Data']}">Inside Airbnb - Get the Data</a>.
        Dictionarul oficial al campurilor este disponibil in 
        <a href="{SOURCE_URLS['Inside Airbnb - Data Dictionary']}">Inside Airbnb Data Dictionary</a>.
        Pentru Barcelona, campurile de pret si venit estimat sunt lipsa in fisierul existent, deci analiza pretului
        si regresia de pret se aplica pe inregistrarile Antwerp cu pret observat.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Structura pietei pe tipuri de cazare")
    room_data = room_type_summary(filtered)
    chart = altair_bar(
        room_data,
        x="room_type:N",
        y="listings:Q",
        color="city:N",
        tooltip=["city", "room_type", "listings", "avg_rating", "median_price", "avg_availability"],
    )
    st.altair_chart(chart, width="stretch")

elif section == "Preprocesare":
    st.subheader("Valori lipsa")
    important_columns = [
        "city",
        "price_night",
        "review_scores_rating",
        "bathrooms",
        "bedrooms",
        "beds",
        "host_response_rate_pct",
        "host_acceptance_rate_pct",
        "estimated_revenue_l365d",
        "neighbourhood_group_cleansed",
    ]
    st.dataframe(
        missing_value_table(filtered[important_columns]),
        width="stretch",
        hide_index=True,
        height=360,
    )

    st.subheader("Tratarea valorilor extreme")
    st.dataframe(outlier_summary(filtered), width="stretch", hide_index=True)
    priced = filtered[filtered["price_night"].notna()].copy()
    if not priced.empty:
        box = (
            alt.Chart(priced)
            .mark_boxplot(extent="min-max")
            .encode(
                x=alt.X("city:N"),
                y=alt.Y("price_night:Q", title="Pret/noapte"),
                color="city:N",
                tooltip=["city", "price_night"],
            )
            .properties(height=320)
        )
        st.altair_chart(box, width="stretch")

    st.subheader("Codificare si scalare")
    st.dataframe(encoded_scaled_sample(filtered), width="stretch", hide_index=True)
    st.markdown(
        """
        Variabilele `host_is_superhost` si `instant_bookable` sunt codificate binar, facilitatile sunt transformate
        in indicatori si numar total de facilitati, iar variabilele numerice sunt scalate cu StandardScaler pentru
        modelele de clusterizare si clasificare.
        """
    )

elif section == "Statistici si agregari":
    st.subheader("Agregari pandas pe oras si tip de camera")
    st.dataframe(room_type_summary(filtered), width="stretch", hide_index=True)

    st.subheader("Cartiere cu cel putin 20 de anunturi")
    neigh = neighbourhood_summary(filtered, min_listings=20)
    st.dataframe(neigh, width="stretch", hide_index=True, height=420)

    st.subheader("Functii de grup: comparatii fata de media orasului")
    group_cols = [
        "city",
        "neighbourhood",
        "room_type",
        "review_scores_rating_filled",
        "rating_vs_city_mean",
        "availability_365",
        "availability_vs_city_mean",
        "neighbourhood_listing_count",
    ]
    st.dataframe(
        filtered[group_cols]
        .sort_values(["city", "neighbourhood_listing_count"], ascending=[True, False])
        .head(500),
        width="stretch",
        hide_index=True,
        height=360,
    )

    st.subheader("Corelatii pentru variabile numerice")
    st.dataframe(correlation_table(filtered), width="stretch")

elif section == "Grafice si geopandas":
    st.subheader("Distributii si relatii vizuale")
    col1, col2 = st.columns(2)
    with col1:
        availability = (
            alt.Chart(filtered)
            .mark_bar()
            .encode(
                x=alt.X("availability_365:Q", bin=alt.Bin(maxbins=35), title="Zile disponibile/an"),
                y=alt.Y("count():Q", title="Anunturi"),
                color=alt.Color("city:N", scale=alt.Scale(scheme="tableau10")),
                tooltip=["city", "count()"],
            )
            .properties(height=330)
        )
        st.altair_chart(availability, width="stretch")
    with col2:
        rating = (
            alt.Chart(filtered.dropna(subset=["review_scores_rating"]))
            .mark_circle(opacity=0.45, size=45)
            .encode(
                x=alt.X("number_of_reviews:Q", scale=alt.Scale(type="sqrt"), title="Numar review-uri"),
                y=alt.Y("review_scores_rating:Q", title="Rating"),
                color=alt.Color("city:N", scale=alt.Scale(scheme="tableau10")),
                tooltip=["city", "neighbourhood", "room_type", "number_of_reviews", "review_scores_rating"],
            )
            .properties(height=330)
        )
        st.altair_chart(rating, width="stretch")

    priced = filtered[filtered["price_night"].notna()]
    if not priced.empty:
        st.subheader("Pret si capacitate pentru anunturile cu pret observat")
        price_scatter = (
            alt.Chart(priced)
            .mark_circle(opacity=0.55, size=55)
            .encode(
                x=alt.X("accommodates:Q", title="Capacitate"),
                y=alt.Y("price_winsorized:Q", title="Pret/noapte winsorizat"),
                color=alt.Color("room_type:N", scale=alt.Scale(scheme="tableau10")),
                tooltip=["city", "neighbourhood", "room_type", "accommodates", "price_night"],
            )
            .properties(height=360)
        )
        st.altair_chart(price_scatter, width="stretch")

    st.subheader("GeoDataFrame si harta punctelor")
    gdf = make_geodataframe(filtered)
    bounds = gdf.total_bounds
    geo_summary = pd.DataFrame(
        {
            "Indicator": ["Puncte geografice", "CRS", "Longitudine min", "Latitudine min", "Longitudine max", "Latitudine max"],
            "Valoare": [
                str(len(gdf)),
                str(gdf.crs),
                str(round(bounds[0], 5)),
                str(round(bounds[1], 5)),
                str(round(bounds[2], 5)),
                str(round(bounds[3], 5)),
            ],
        }
    )
    st.dataframe(geo_summary, width="stretch", hide_index=True)

    map_df = filtered.dropna(subset=["latitude", "longitude"]).sample(
        min(5000, filtered.dropna(subset=["latitude", "longitude"]).shape[0]),
        random_state=42,
    )
    midpoint = (map_df["latitude"].mean(), map_df["longitude"].mean())
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[longitude, latitude]",
        get_fill_color="[36, 116, 181, 145]",
        get_radius=70,
        pickable=True,
    )
    view_state = pdk.ViewState(latitude=midpoint[0], longitude=midpoint[1], zoom=10, pitch=0)
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{city}\n{neighbourhood}\n{room_type}"},
        )
    )

elif section == "Scikit-learn":
    st.subheader("Clusterizare KMeans")
    n_clusters = st.slider("Numar clustere", 3, 7, 4)
    clustered, profile, silhouette = cached_cluster(filtered, n_clusters)
    col1, col2 = st.columns([1, 3])
    col1.metric("Silhouette score", format_number(silhouette, 3))
    col2.dataframe(profile, width="stretch", hide_index=True)

    cluster_chart = (
        alt.Chart(profile)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("cluster:N", title="Cluster"),
            y=alt.Y("listings:Q", title="Anunturi"),
            color=alt.Color("cluster:N", scale=alt.Scale(scheme="tableau10"), legend=None),
            tooltip=list(profile.columns),
        )
        .properties(height=320)
    )
    st.altair_chart(cluster_chart, width="stretch")

    st.subheader("Regresie logistica: probabilitatea unui rating ridicat")
    metrics, coefficients = cached_logistic(filtered)
    c1, c2, c3 = st.columns(3)
    c1.metric("Acuratete", format_number(metrics["accuracy"], 3))
    c2.metric("ROC AUC", format_number(metrics["roc_auc"], 3))
    c3.metric("Rata rating ridicat", format_number(metrics["positive_rate"] * 100, 1) + "%")
    st.dataframe(coefficients, width="stretch", hide_index=True)

    coef_chart = (
        alt.Chart(coefficients)
        .mark_bar()
        .encode(
            x=alt.X("coeficient:Q"),
            y=alt.Y("feature:N", sort="-x"),
            color=alt.condition(alt.datum.coeficient > 0, alt.value("#2474b5"), alt.value("#b55a30")),
            tooltip=["feature", "coeficient"],
        )
        .properties(height=360)
    )
    st.altair_chart(coef_chart, width="stretch")

    confusion = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Real sub 4.8", "Real peste 4.8"],
        columns=["Prezicere sub 4.8", "Prezicere peste 4.8"],
    )
    st.dataframe(confusion, width="stretch")

elif section == "Statsmodels":
    st.subheader("Regresie multipla OLS pentru pret")
    try:
        ols = cached_ols(filtered)
    except ValueError:
        st.warning("Filtrele curente nu lasa suficiente inregistrari cu pret observat pentru regresie.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observatii", format_number(ols["nobs"]))
    c2.metric("R patrat", format_number(ols["r2"], 3))
    c3.metric("R patrat ajustat", format_number(ols["adj_r2"], 3))
    c4.metric("AIC", format_number(ols["aic"], 1))

    st.dataframe(ols["coef"], width="stretch", hide_index=True, height=420)
    fitted_chart = (
        alt.Chart(ols["fitted"])
        .mark_circle(opacity=0.55)
        .encode(
            x=alt.X("log_price:Q", title="Log pret observat"),
            y=alt.Y("predicted:Q", title="Log pret estimat"),
            color=alt.Color("room_type:N", scale=alt.Scale(scheme="tableau10")),
            tooltip=["room_type", "log_price", "predicted"],
        )
        .properties(height=380)
    )
    st.altair_chart(fitted_chart, width="stretch")

    st.markdown(
        """
        Modelul foloseste pretul winsorizat ca variabila dependenta, prin transformare logaritmica.
        Coeficientii `impact_pct` exprima aproximativ modificarea procentuala a pretului pentru o crestere cu o unitate
        a variabilei explicative, mentinand constante celelalte caracteristici.
        """
    )

elif section == "Export si concluzii":
    st.subheader("Tabel filtrat pentru export")
    export_columns = [
        "city",
        "listing_id",
        "name",
        "neighbourhood",
        "district",
        "room_type",
        "accommodates",
        "price_night",
        "price_winsorized",
        "review_scores_rating",
        "availability_365",
        "number_of_reviews",
        "amenities_count",
        "distance_to_center_km",
    ]
    export_df = filtered[export_columns].copy()
    st.dataframe(export_df.head(1000), width="stretch", hide_index=True, height=420)
    st.download_button(
        "Descarca CSV",
        export_df.to_csv(index=False).encode("utf-8"),
        file_name="airbnb_filtrat.csv",
        mime="text/csv",
    )

    st.subheader("Interpretari economice")
    st.markdown(
        """
        - Piata este dominata de locuintele intregi, ceea ce sugereaza o orientare comerciala puternica a ofertei.
        - In Barcelona exista volum mult mai mare de anunturi, dar fisierul local nu contine preturi, deci comparatia
          economica directa pe pret se face doar unde pretul este observat.
        - Ratingurile ridicate sunt asociate mai degraba cu calitatea semnalata de review-uri, facilitati, distanta si
          profilul gazdei decat cu un singur factor izolat.
        - Valorile extreme ale pretului trebuie tratate inaintea regresiei pentru a evita coeficienti dominati de
          cateva proprietati atipice.
        """
    )
