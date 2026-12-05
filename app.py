
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

st.set_page_config(
    page_title="Customer Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #101C2C;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stRadio label {
    background: transparent;
    padding: 10px 12px;
    border-radius: 9px;
}

/* HEADER */
.main-header {
    background: linear-gradient(120deg, #14263D, #1E4960);
    padding: 30px 35px;
    border-radius: 18px;
    margin-bottom: 25px;
    color: white;
}

.main-header h1 {
    font-size: 30px;
    font-weight: 800;
    margin: 0;
    color: white;
}

.main-header p {
    font-size: 14px;
    color: #C8D8E8;
    margin-top: 8px;
}

/* SECTION */
.section-title {
    color: #172B43;
    font-size: 21px;
    font-weight: 800;
    margin-top: 20px;
    margin-bottom: 15px;
}

/* KPI CARD */
.kpi-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E9EEF4;
    box-shadow: 0 3px 12px rgba(20, 38, 61, 0.04);
    min-height: 125px;
}

.kpi-label {
    color: #8290A3;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #172B43;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-icon {
    font-size: 22px;
}

/* INFO CARD */
.info-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E9EEF4;
    margin-bottom: 15px;
}

/* TABLE */
.stDataFrame {
    border-radius: 12px;
}

/* BUTTON */
.stButton > button {
    background: #167D83;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #11666B;
    color: white;
}

/* SELECTBOX */
.stSelectbox, .stNumberInput {
    border-radius: 10px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #9AA7B6;
    font-size: 12px;
    padding: 25px;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")

    data = data.rename(columns={
        "Annual Income (k$)": "Income",
        "Spending Score (1-100)": "Score"
    })

    return data


try:
    df = load_data()
except FileNotFoundError:
    st.error("File Mall_Customers.csv tidak ditemukan. Pastikan file berada di folder yang sama dengan app.py.")
    st.stop()


X = df[["Income", "Score"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with st.sidebar:

    st.markdown("""
    <div style="padding: 15px 5px 25px 5px;">
        <div style="font-size: 30px;">◈</div>
        <div style="font-size: 21px; font-weight: 800;">
            MALL<span style="color:#35C4B1;"> ANALYTICS</span>
        </div>
        <div style="font-size: 11px; color:#AAB8C8;">
            CUSTOMER SEGMENTATION SYSTEM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    menu = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Dataset",
            "Visualisasi",
            "Clustering",
            "Prediksi Segmen"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("### ⚙️ Pengaturan Model")

    k = st.slider(
        "Jumlah Cluster",
        min_value=2,
        max_value=10,
        value=5
    )

    st.markdown("---")

    st.markdown("""
    <div style="font-size:12px; color:#AAB8C8;">
        <b>PROJECT INFORMATION</b><br><br>
        Project: Mall Customer Segmentation<br>
        Dataset: Mall Customers<br>
        Algorithm: K-Means & Agglomerative
    </div>
    """, unsafe_allow_html=True)


kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["KMeans"] = kmeans.fit_predict(X_scaled)

agg = AgglomerativeClustering(
    n_clusters=k,
    linkage="ward"
)

df["Agglomerative"] = agg.fit_predict(X_scaled)


def header(title, subtitle):
    st.markdown(f"""
    <div class="main-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def kpi(label, value, icon):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def chart_style():
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#E9EEF4",
            "axes.edgecolor": "#E9EEF4",
            "font.family": "sans-serif"
        }
    )


chart_style()


if menu == "Overview":

    header(
        "Customer Analytics Dashboard",
        "Explore customer behavior, spending patterns, and segmentation results."
    )

    st.markdown('<div class="section-title">Business Overview</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi("Total Customers", f"{len(df):,}", "👥")

    with c2:
        kpi("Average Income", f"${df['Income'].mean():.1f}K", "💰")

    with c3:
        kpi("Average Spending", f"{df['Score'].mean():.1f}", "🛍️")

    with c4:
        kpi("Total Clusters", str(k), "🎯")

    st.markdown('<div class="section-title">Customer Insights</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1.5, 1])

    with col1:

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=df,
            x="Income",
            y="Score",
            hue="KMeans",
            palette="viridis",
            s=85,
            alpha=0.85,
            ax=ax
        )

        ax.set_title(
            "Customer Segmentation Overview",
            fontsize=15,
            fontweight="bold",
            pad=15
        )

        ax.set_xlabel("Annual Income (k$)")
        ax.set_ylabel("Spending Score")

        sns.despine()
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        gender = df["Gender"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 5))

        ax.pie(
            gender.values,
            labels=gender.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#167D83", "#F2B76C"],
            wedgeprops={"width": 0.42, "edgecolor": "white"},
            textprops={"fontsize": 11}
        )

        ax.set_title(
            "Customer Gender Distribution",
            fontsize=14,
            fontweight="bold"
        )

        st.pyplot(fig)
        plt.close(fig)

    st.markdown('<div class="section-title">Customer Summary</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Highest Income", f"{df['Income'].max()}K")
        st.caption("Maximum annual income")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Highest Spending", df["Score"].max())
        st.caption("Maximum spending score")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.metric("Average Age", f"{df['Age'].mean():.1f}")
        st.caption("Average customer age")
        st.markdown('</div>', unsafe_allow_html=True)


elif menu == "Dataset":

    header(
        "Customer Dataset",
        "Explore and inspect the mall customer demographic data."
    )

    st.markdown('<div class="section-title">Dataset Information</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        kpi("Total Observations", len(df), "📁")

    with c2:
        kpi("Total Variables", len(df.columns) - 2, "📊")

    with c3:
        kpi("Missing Values", int(df.isnull().sum().sum()), "🔍")

    st.markdown('<div class="section-title">Customer Records</div>',
                unsafe_allow_html=True)

    search = st.text_input(
        "🔎 Cari Customer ID",
        placeholder="Masukkan ID pelanggan..."
    )

    display_df = df[
        ["CustomerID", "Gender", "Age", "Income", "Score"]
    ].copy()

    if search:
        display_df = display_df[
            display_df["CustomerID"].astype(str).str.contains(
                search, case=False
            )
        ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown('<div class="section-title">Descriptive Statistics</div>',
                unsafe_allow_html=True)

    st.dataframe(
        df[["Age", "Income", "Score"]].describe().round(2),
        use_container_width=True
    )



elif menu == "Visualisasi":

    header(
        "Data Visualization",
        "Discover patterns and relationships within customer characteristics."
    )

    st.markdown('<div class="section-title">Distribution Analysis</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:

        selected = st.selectbox(
            "Pilih Variabel",
            ["Age", "Income", "Score"]
        )

        st.markdown('<div class="info-card">', unsafe_allow_html=True)

        st.metric("Mean", round(df[selected].mean(), 2))
        st.metric("Median", round(df[selected].median(), 2))
        st.metric("Standard Deviation", round(df[selected].std(), 2))

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.histplot(
            data=df,
            x=selected,
            kde=True,
            color="#167D83",
            edgecolor="white",
            ax=ax
        )

        ax.set_title(
            f"Distribution of {selected}",
            fontsize=15,
            fontweight="bold"
        )

        sns.despine()
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.markdown('<div class="section-title">Income vs Spending Score</div>',
                unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(11, 5))

    sns.scatterplot(
        data=df,
        x="Income",
        y="Score",
        hue="Gender",
        palette=["#167D83", "#F2B76C"],
        s=85,
        alpha=0.8,
        ax=ax
    )

    ax.set_title(
        "Relationship between Income and Spending Score",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown('<div class="section-title">Correlation Analysis</div>',
                unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        df[["Age", "Income", "Score"]].corr(),
        annot=True,
        cmap="YlGnBu",
        fmt=".2f",
        linewidths=1,
        ax=ax
    )

    ax.set_title(
        "Correlation Matrix",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


elif menu == "Clustering":

    header(
        "Customer Segmentation",
        "Compare K-Means and Agglomerative Clustering algorithms."
    )

    metode = st.selectbox(
        "Pilih Metode Clustering",
        ["KMeans", "Agglomerative"]
    )

    labels = df[metode]

    col1, col2, col3 = st.columns(3)

    with col1:
        kpi("Number of Clusters", k, "🎯")

    with col2:
        kpi("Silhouette Score",
            f"{silhouette_score(X_scaled, labels):.3f}", "📈")

    with col3:
        kpi("Davies-Bouldin",
            f"{davies_bouldin_score(X_scaled, labels):.3f}", "📉")

    st.markdown('<div class="section-title">Cluster Visualization</div>',
                unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.scatterplot(
        data=df,
        x="Income",
        y="Score",
        hue=metode,
        palette="viridis",
        s=100,
        alpha=0.85,
        ax=ax
    )

    ax.set_title(
        f"{metode} Customer Segmentation",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")

    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1))
    sns.despine()
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.markdown('<div class="section-title">Model Evaluation</div>',
                unsafe_allow_html=True)

    ev = pd.DataFrame({
        "Metode": ["KMeans", "Agglomerative"],
        "Silhouette Score": [
            silhouette_score(X_scaled, df["KMeans"]),
            silhouette_score(X_scaled, df["Agglomerative"])
        ],
        "Davies-Bouldin Index": [
            davies_bouldin_score(X_scaled, df["KMeans"]),
            davies_bouldin_score(X_scaled, df["Agglomerative"])
        ],
        "Calinski-Harabasz": [
            calinski_harabasz_score(X_scaled, df["KMeans"]),
            calinski_harabasz_score(X_scaled, df["Agglomerative"])
        ]
    })

    st.dataframe(
        ev.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Silhouette dan Calinski-Harabasz: semakin tinggi semakin baik. "
        "Davies-Bouldin: semakin rendah semakin baik."
    )

    st.markdown('<div class="section-title">Cluster Characteristics</div>',
                unsafe_allow_html=True)

    summary = df.groupby(metode).agg(
        Total_Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Income", "mean"),
        Average_Spending=("Score", "mean")
    ).round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )


elif menu == "Prediksi Segmen":

    header(
        "Customer Segment Prediction",
        "Identify the potential customer segment based on income and spending behavior."
    )

    st.markdown('<div class="section-title">Customer Information</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown('<div class="info-card">', unsafe_allow_html=True)

        st.markdown("#### 💰 Annual Income")

        inc = st.number_input(
            "Annual Income (k$)",
            min_value=0,
            max_value=200,
            value=60
        )

        st.caption("Masukkan estimasi pendapatan tahunan pelanggan.")

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:

        st.markdown('<div class="info-card">', unsafe_allow_html=True)

        st.markdown("#### 🛍️ Spending Score")

        sc = st.number_input(
            "Spending Score (1-100)",
            min_value=1,
            max_value=100,
            value=50
        )

        st.caption("Masukkan skor perilaku belanja pelanggan.")

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("")

    if st.button("🔍 ANALYZE CUSTOMER SEGMENT"):

        hasil = kmeans.predict(
            scaler.transform([[inc, sc]])
        )[0]

        rata = df[df["KMeans"] == hasil][
            ["Age", "Income", "Score"]
        ].mean().round(2)

        jumlah = (df["KMeans"] == hasil).sum()

        st.markdown("---")

        st.markdown(
            f"""
            <div style="
                background: linear-gradient(120deg,#14263D,#167D83);
                padding:30px;
                border-radius:16px;
                color:white;
                text-align:center;
            ">
                <div style="font-size:14px;color:#C8D8E8;">
                    PREDICTION RESULT
                </div>
                <div style="font-size:38px;font-weight:800;margin:10px;">
                    CLUSTER {hasil}
                </div>
                <div style="font-size:13px;color:#D5E8E8;">
                    Customer successfully assigned to a segment
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Segment Characteristics</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            kpi("Average Age", rata["Age"], "👤")

        with c2:
            kpi("Average Income", f"{rata['Income']}K", "💰")

        with c3:
            kpi("Average Spending", rata["Score"], "🛍️")

        st.info(
            f"Cluster ini terdiri dari {jumlah} pelanggan "
            "pada dataset yang digunakan."
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.scatterplot(
            data=df,
            x="Income",
            y="Score",
            hue="KMeans",
            palette="viridis",
            s=75,
            alpha=0.65,
            ax=ax
        )

        ax.scatter(
            inc,
            sc,
            color="#FF5733",
            marker="*",
            s=350,
            edgecolor="black",
            label="New Customer",
            zorder=10
        )

        ax.legend(bbox_to_anchor=(1.02, 1))
        ax.set_title(
            "New Customer Position",
            fontsize=15,
            fontweight="bold"
        )

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)



st.markdown("""
<div class="footer">
    CUSTOMER ANALYTICS DASHBOARD<br>
    Mall Customer Segmentation | K-Means & Agglomerative Clustering
</div>
""", unsafe_allow_html=True)
