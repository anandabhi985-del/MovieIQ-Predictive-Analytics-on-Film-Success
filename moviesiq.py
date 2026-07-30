import streamlit as st
import pandas as pd
import ast
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="MovieIQ", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")
    df["success"] = (df.revenue > df.budget).astype(int)
    df["genre_list"] = df.genres.apply(lambda x: [d["name"] for d in ast.literal_eval(x)])
    df["primary_genre"] = df.genre_list.apply(lambda g: g[0] if g else None)
    return df

df = load_data()
st.title("🎬 MovieIQ — Predictive Analytics on Film Success")

st.sidebar.header("Filters")

genres = sorted(df.primary_genre.dropna().unique())
selected_genres = st.sidebar.multiselect("Genre", options=genres, default=genres)

min_vote = st.sidebar.slider(
    "Minimum vote average",
    float(df.vote_average.min()), float(df.vote_average.max()),
    float(df.vote_average.min())
)

filtered_df = df[df.primary_genre.isin(selected_genres) & (df.vote_average >= min_vote)]
st.sidebar.write(f"Showing {len(filtered_df)} of {len(df)} movies")

st.header("Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.scatterplot(data=filtered_df, x="budget", y="revenue", hue="success", ax=ax)
    ax.set_title("Budget vs Revenue")
    st.pyplot(fig)

with col2:
    fig2, ax2 = plt.subplots()
    filtered_df.groupby("primary_genre").success.mean().sort_values().plot(kind="barh", ax=ax2)
    ax2.set_title("Success Rate by Genre")
    st.pyplot(fig2)

    st.header("Statistical Tests")

t, p = stats.ttest_ind(df[df.success==1].popularity, df[df.success==0].popularity)
st.write(f"**T-test (popularity vs success):** t = {t:.3f}, p = {p:.4f}")
if p < 0.05:
    st.success("Statistically significant difference in popularity between successful and unsuccessful movies.")
else:
    st.info("No statistically significant difference found.")

table = pd.crosstab(df.primary_genre, df.success)
chi2, pval, dof, expected = stats.chi2_contingency(table)
st.write(f"**Chi-square (genre vs success):** chi2 = {chi2:.3f}, p = {pval:.4f}")

@st.cache_resource
def train_model(df):
    X = df[["budget", "popularity", "runtime", "vote_average"]]
    y = df["success"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc

model, acc = train_model(df)

st.header("Predict a Movie's Success")
st.write(f"Model test accuracy: {acc:.2%}")

col1, col2 = st.columns(2)
with col1:
    input_budget = st.number_input("Budget ($)", min_value=0, value=50_000_000, step=1_000_000)
    input_popularity = st.slider("Popularity", 0.0, 100.0, 50.0)
with col2:
    input_runtime = st.number_input("Runtime (minutes)", min_value=1, value=120)
    input_vote = st.slider("Expected vote average", 0.0, 10.0, 6.0)

if st.button("Predict"):
    input_df = pd.DataFrame([[input_budget, input_popularity, input_runtime, input_vote]],
                             columns=["budget", "popularity", "runtime", "vote_average"])
    prediction = model.predict(input_df)[0]
    if prediction == 1:
        st.success("🎉 Predicted: SUCCESS")
    else:
        st.error("📉 Predicted: NOT SUCCESSFUL")

        