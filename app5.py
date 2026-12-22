import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

st.set_page_config(
    page_title="Spam Message Classifier",
    page_icon="📩",
    layout="wide"
)

st.title("📩 SMS Spam Message Classification")
st.write("Explore the SMS dataset, train ML models, and check whether a message is Spam or Ham.")

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload SMS dataset (TSV or CSV)",
    type=["tsv", "txt", "csv"]
)

@st.cache_data
def read_dataset(file_bytes, file_name):
    from io import BytesIO
    sep = "\t" if file_name.lower().endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(BytesIO(file_bytes), sep=sep)

    # Support the common UCI SMS Spam Collection format without headers.
    if not {"label", "message"}.issubset(set(df.columns)) and df.shape[1] >= 2:
        first_two = df.columns[:2].tolist()
        df = df.rename(columns={first_two[0]: "label", first_two[1]: "message"})

    # Also support common alternative column names.
    rename_map = {}
    for col in df.columns:
        normalized = str(col).strip().lower()
        if normalized in ["v1", "category", "class", "target"]:
            rename_map[col] = "label"
        elif normalized in ["v2", "text", "sms", "msg"]:
            rename_map[col] = "message"
    df = df.rename(columns=rename_map)

    if not {"label", "message"}.issubset(df.columns):
        raise ValueError("Dataset must contain two columns: label and message.")
    df = df[["label", "message"]].dropna().copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    df = df[df["message"] != ""]
    if df.empty:
        raise ValueError("No valid ham/spam messages were found in the dataset.")
    return df

if uploaded_file is None:
    st.info(
        "Upload your SMS dataset from the sidebar to start. "
        "The dataset should contain a label column (ham/spam) and a message column. "
        "Your notebook's smsspamcollection.tsv file is supported."
    )
    st.stop()

try:
    data = read_dataset(uploaded_file.getvalue(), uploaded_file.name)
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

st.sidebar.success(f"Loaded {len(data):,} messages")
balance_data = st.sidebar.checkbox(
    "Balance classes (downsample Ham)",
    value=True,
    help="This follows the balancing approach used in your notebook."
)

# Prepare data using the notebook's downsampling approach.
model_data = data.copy()
if balance_data:
    ham = model_data[model_data["label"] == "ham"]
    spam = model_data[model_data["label"] == "spam"]
    if len(ham) and len(spam):
        ham = ham.sample(n=min(len(ham), len(spam)), random_state=42)
        model_data = pd.concat([ham, spam], ignore_index=True).sample(
            frac=1, random_state=42
        ).reset_index(drop=True)

# Feature columns used for EDA
model_data["length"] = model_data["message"].str.len()
model_data["punct"] = model_data["message"].apply(
    lambda message: sum(1 for char in message if not char.isalnum() and not char.isspace())
)

total = len(model_data)
spam_count = int((model_data["label"] == "spam").sum())
ham_count = int((model_data["label"] == "ham").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Messages", f"{total:,}")
m2.metric("Ham Messages", f"{ham_count:,}")
m3.metric("Spam Messages", f"{spam_count:,}")
m4.metric("Spam Percentage", f"{spam_count / total * 100:.1f}%" if total else "0%")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Dataset Overview", "EDA & Visualizations", "Model Performance", "Try a Message"]
)

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(model_data.head(20), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Dataset Shape")
        st.write(f"Rows: **{model_data.shape[0]:,}**")
        st.write(f"Columns: **{model_data.shape[1]}**")
    with right:
        st.subheader("Label Distribution")
        st.dataframe(
            model_data["label"].value_counts().rename_axis("Label").reset_index(name="Count"),
            use_container_width=True
        )

    st.subheader("Missing Values")
    st.dataframe(
        model_data.isnull().sum().rename("Missing Values").to_frame(),
        use_container_width=True
    )

with tab2:
    st.subheader("Message Label Distribution")
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=model_data, x="label", order=["ham", "spam"], ax=ax)
    ax.set_xlabel("Message Type")
    ax.set_ylabel("Count")
    ax.set_title("Ham vs Spam Messages")
    st.pyplot(fig)
    plt.close(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Message Length Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=model_data, x="length", hue="label",
            bins=40, kde=True, element="step", ax=ax
        )
        ax.set_xlabel("Number of Characters")
        ax.set_title("Message Length by Label")
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Punctuation Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(
            data=model_data, x="punct", hue="label",
            bins=30, kde=True, element="step", ax=ax
        )
        ax.set_xlabel("Punctuation Count")
        ax.set_title("Punctuation by Label")
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("Train and Evaluate Models")
    model_choice = st.selectbox(
        "Select Machine Learning Model",
        ["Random Forest", "SVM"]
    )
    test_size = st.slider("Test data size (%)", 10, 40, 30, 5) / 100

    if st.button("Train Model", type="primary"):
        X = model_data["message"]
        y = model_data["label"]

        if y.value_counts().min() < 2:
            st.error("At least two examples of each class are required for train/test split.")
        else:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y,
                    test_size=test_size,
                    random_state=0,
                    shuffle=True,
                    stratify=y
                )

                if model_choice == "Random Forest":
                    model = Pipeline([
                        ("tfidf", TfidfVectorizer()),
                        ("classifier", RandomForestClassifier(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=-1
                        ))
                    ])
                else:
                    model = Pipeline([
                        ("tfidf", TfidfVectorizer()),
                        ("classifier", SVC(C=100, gamma="auto"))
                    ])

                with st.spinner("Training model..."):
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)

                accuracy = accuracy_score(y_test, predictions)
                st.session_state["spam_model"] = model
                st.session_state["spam_model_name"] = model_choice

                st.metric("Accuracy", f"{accuracy * 100:.2f}%")

                report = classification_report(
                    y_test, predictions, output_dict=True, zero_division=0
                )
                st.subheader("Classification Report")
                st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

                st.subheader("Confusion Matrix")
                labels = ["ham", "spam"]
                cm = confusion_matrix(y_test, predictions, labels=labels)
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax
                )
                ax.set_xlabel("Predicted Label")
                ax.set_ylabel("Actual Label")
                st.pyplot(fig)
                plt.close(fig)

            except Exception as e:
                st.error(f"Model training failed: {e}")

    if "spam_model" in st.session_state:
        st.success(f"Trained model available: {st.session_state['spam_model_name']}")

with tab4:
    st.subheader("Test Your Own SMS")
    message = st.text_area(
        "Enter a message",
        placeholder="Example: Congratulations! You have won a prize. Call now..."
    )

    if st.button("Predict Message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        elif "spam_model" not in st.session_state:
            st.warning("Please train a model first in the Model Performance tab.")
        else:
            prediction = st.session_state["spam_model"].predict([message.strip()])[0]
            if prediction == "spam":
                st.error("🚨 SPAM MESSAGE")
            else:
                st.success("✅ HAM MESSAGE (Not Spam)")

st.caption("Built using Streamlit, Pandas, Scikit-learn, TF-IDF, Random Forest and SVM.")
