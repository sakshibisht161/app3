import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
from pathlib import Path

st.set_page_config(
    page_title="Titanic EDA Dashboard",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Dataset - Exploratory Data Analysis")
st.write("Explore passenger details, missing values, survival patterns and distributions.")

# Load a dataset committed beside this app, or let the user upload one.
@st.cache_data
def load_csv_from_path(file_path):
    file_path = Path(file_path)
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as z:
            csv_files = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("The ZIP file does not contain a CSV file.")
            # Prefer the common Titanic training file when available.
            selected = next((n for n in csv_files if Path(n).name.lower() == "train.csv"), csv_files[0])
            with z.open(selected) as f:
                return pd.read_csv(f)
    return pd.read_csv(file_path)

@st.cache_data
def load_uploaded_file(file_bytes, file_name):
    from io import BytesIO
    if file_name.lower().endswith(".zip"):
        with zipfile.ZipFile(BytesIO(file_bytes)) as z:
            csv_files = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not csv_files:
                raise ValueError("The ZIP file does not contain a CSV file.")
            selected = next((n for n in csv_files if Path(n).name.lower() == "train.csv"), csv_files[0])
            with z.open(selected) as f:
                return pd.read_csv(f)
    return pd.read_csv(BytesIO(file_bytes))

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Titanic CSV or ZIP file",
    type=["csv", "zip"]
)

df = None
try:
    if uploaded_file is not None:
        df = load_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
        st.sidebar.success(f"Loaded: {uploaded_file.name}")
    else:
        # Put train.csv, Titanic.csv, or archive.zip in the same GitHub folder as app4.py.
        candidates = ["train.csv", "Titanic.csv", "titanic.csv", "archive.zip"]
        for candidate in candidates:
            if Path(candidate).exists():
                df = load_csv_from_path(candidate)
                st.sidebar.success(f"Loaded: {candidate}")
                break
except Exception as error:
    st.error(f"Could not read the dataset: {error}")

if df is None:
    st.info(
        "Please upload your Titanic CSV/ZIP file using the sidebar. "
        "For automatic loading after deployment, add train.csv (or Titanic.csv/archive.zip) "
        "to the same GitHub repository folder as app4.py."
    )
    st.stop()

required_columns = {"Survived", "Pclass", "Sex", "Age", "Fare", "Embarked"}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    st.error(
        "This does not appear to be the Titanic dataset used in the notebook. "
        f"Missing columns: {', '.join(sorted(missing_columns))}"
    )
    st.stop()

# Sidebar filters
st.sidebar.header("Filters")
classes = sorted(df["Pclass"].dropna().unique().tolist())
selected_classes = st.sidebar.multiselect("Passenger class", classes, default=classes)
sex_options = sorted(df["Sex"].dropna().unique().tolist())
selected_sex = st.sidebar.multiselect("Gender", sex_options, default=sex_options)

filtered_df = df[
    df["Pclass"].isin(selected_classes) &
    df["Sex"].isin(selected_sex)
].copy()

# KPI cards
total_passengers = len(filtered_df)
survived_count = int((filtered_df["Survived"] == 1).sum())
not_survived_count = int((filtered_df["Survived"] == 0).sum())
survival_rate = (survived_count / total_passengers * 100) if total_passengers else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Passengers", f"{total_passengers:,}")
c2.metric("Survived", f"{survived_count:,}")
c3.metric("Did Not Survive", f"{not_survived_count:,}")
c4.metric("Survival Rate", f"{survival_rate:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Data Quality", "Visual Analysis", "Insights & Data"]
)

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(filtered_df.head(10), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Dataset Shape")
        st.write(f"Rows: **{df.shape[0]}**")
        st.write(f"Columns: **{df.shape[1]}**")
    with b:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.subheader("Column Data Types")
    dtype_df = df.dtypes.astype(str).rename("Data Type").to_frame()
    st.dataframe(dtype_df, use_container_width=True)

with tab2:
    st.subheader("Missing Values")
    missing = df.isnull().sum().sort_values(ascending=False)
    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values,
        "Missing Percentage": (missing.values / len(df) * 100).round(2)
    })
    st.dataframe(missing_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    missing_nonzero = missing[missing > 0]
    if len(missing_nonzero):
        sns.barplot(x=missing_nonzero.index, y=missing_nonzero.values, ax=ax)
        ax.set_title("Missing Values by Column")
        ax.set_xlabel("Column")
        ax.set_ylabel("Missing count")
        ax.tick_params(axis="x", rotation=35)
    else:
        ax.text(0.5, 0.5, "No missing values found", ha="center", va="center")
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

    st.write("Duplicate rows:", int(df.duplicated().sum()))

with tab3:
    st.subheader("Passenger and Survival Distributions")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered_df, x="Survived", ax=ax)
        ax.set_title("Survival Count (0 = No, 1 = Yes)")
        ax.set_xlabel("Survived")
        ax.set_ylabel("Passenger count")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        filtered_df["Embarked"].value_counts().plot(
            kind="pie", autopct="%1.1f%%", ax=ax, ylabel=""
        )
        ax.set_title("Embarkation Port Distribution")
        st.pyplot(fig)
        plt.close(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered_df, x="Pclass", ax=ax)
        ax.set_title("Distribution of Passenger Class")
        ax.set_xlabel("Passenger class")
        ax.set_ylabel("Passenger count")
        st.pyplot(fig)
        plt.close(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered_df, x="Sex", ax=ax)
        ax.set_title("Male and Female Passenger Count")
        ax.set_xlabel("Gender")
        ax.set_ylabel("Passenger count")
        st.pyplot(fig)
        plt.close(fig)

    col5, col6 = st.columns(2)
    with col5:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=filtered_df, x="Age", kde=True, ax=ax)
        ax.set_title("Age Distribution")
        st.pyplot(fig)
        plt.close(fig)

    with col6:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=filtered_df, x="Fare", kde=True, ax=ax)
        ax.set_title("Fare Distribution")
        st.pyplot(fig)
        plt.close(fig)

    col7, col8 = st.columns(2)
    with col7:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered_df, x="Sex", hue="Survived", ax=ax)
        ax.set_title("Survival by Gender")
        ax.set_xlabel("Gender")
        ax.set_ylabel("Passenger count")
        st.pyplot(fig)
        plt.close(fig)

    with col8:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=filtered_df, x="Pclass", hue="Survived", ax=ax)
        ax.set_title("Survival by Passenger Class")
        ax.set_xlabel("Passenger class")
        ax.set_ylabel("Passenger count")
        st.pyplot(fig)
        plt.close(fig)

    col9, col10 = st.columns(2)
    with col9:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.kdeplot(
            data=filtered_df.dropna(subset=["Age"]),
            x="Age", hue="Survived", fill=True, common_norm=False, ax=ax
        )
        ax.set_title("Age Distribution by Survival")
        st.pyplot(fig)
        plt.close(fig)

    with col10:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.kdeplot(
            data=filtered_df.dropna(subset=["Fare"]),
            x="Fare", hue="Survived", fill=True, common_norm=False, ax=ax
        )
        ax.set_title("Fare Distribution by Survival")
        st.pyplot(fig)
        plt.close(fig)

with tab4:
    st.subheader("Survival Summary")
    survival_summary = (
        filtered_df.groupby("Survived")
        .size()
        .rename(index={0: "Did not survive", 1: "Survived"})
        .rename("Passenger Count")
        .to_frame()
    )
    st.dataframe(survival_summary, use_container_width=True)

    st.subheader("Embarkation Counts")
    st.dataframe(
        filtered_df["Embarked"].value_counts(dropna=False).rename("Count").to_frame(),
        use_container_width=True
    )

    st.subheader("Sorted Dataset")
    sort_column = st.selectbox("Sort by column", df.columns.tolist())
    ascending = st.checkbox("Ascending order", value=True)
    st.dataframe(
        filtered_df.sort_values(sort_column, ascending=ascending),
        use_container_width=True
    )

    st.download_button(
        "Download filtered dataset as CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="titanic_filtered_data.csv",
        mime="text/csv"
    )

st.caption("Titanic EDA dashboard built with Streamlit, Pandas, Matplotlib and Seaborn.")
