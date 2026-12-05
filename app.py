import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

st.set_page_config(
    page_title="PHANTASIA | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Cinzel:wght@500;600;700;800&display=swap');
:root { --ink:#101426; --navy:#171b35; --gold:#e8c77b; --ice:#c8d8f4; --violet:#8c83d9; }
.stApp { background: radial-gradient(circle at 85% 5%, #e9e6f7 0, #f5f3f8 35%, #f7f6f3 75%); color:var(--ink); }
.block-container { max-width:1500px; padding:2rem 3rem 3rem; }
header[data-testid="stHeader"] { background:transparent; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#11152b,#202442 70%,#292849); border-right:1px solid #343653; }
section[data-testid="stSidebar"] .block-container { padding:1.7rem 1.15rem; }
section[data-testid="stSidebar"] * { color:#f1efff; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:10px 12px; border-radius:12px; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#343653; }
section[data-testid="stSidebar"] hr { border-color:#41445f; }
.brand { padding:8px 0 22px; }
.brand-mark { color:#f3d994; font-size:28px; margin-bottom:8px; text-shadow:0 0 18px #e8c77b; }
.brand-name { font-family:'Cinzel',serif; font-size:22px; font-weight:800; letter-spacing:2px; }
.brand-caption { color:#b6bad4; font-size:9px; letter-spacing:2.5px; margin-top:5px; }
.eyebrow { color:#9a7b3f; font-size:10px; font-weight:800; letter-spacing:3px; margin-bottom:8px; }
.page-title { font-family:'Cinzel',serif; font-size:32px; font-weight:800; color:#1b203b; letter-spacing:.3px; margin-bottom:5px; }
.page-subtitle { color:#777d92; font-size:13px; margin-bottom:22px; }
.hero { background:linear-gradient(110deg,rgba(16,20,42,.98),rgba(34,37,72,.94) 58%,rgba(68,59,99,.82)); border:1px solid #77709a; border-radius:24px; padding:30px 32px; color:white; box-shadow:0 18px 45px #25234222; position:relative; overflow:hidden; }
.hero:before { content:'✦  ·  ✧      ✦       ·       ✧'; position:absolute; top:15px; right:25px; color:#e8d39a; letter-spacing:12px; opacity:.65; }
.hero-kicker { color:#f0d99d; font-size:10px; font-weight:800; letter-spacing:3px; margin-bottom:14px; }
.hero h2 { color:#fff; font-family:'Cinzel',serif; font-size:27px; line-height:1.35; margin:0 0 10px; }
.hero p { color:#d2d4e7; font-size:13px; line-height:1.8; max-width:650px; margin:0; }
.hero-note { color:#f0d99d; font-size:10px; letter-spacing:2px; margin-top:20px; }
.phainon-frame { border:1px solid #cbb77d; border-radius:18px; overflow:hidden; box-shadow:0 12px 35px #05081755; }
.kpi { background:linear-gradient(145deg,#fff,#f5f2fa); border:1px solid #e5dfed; border-radius:17px; padding:18px 19px; min-height:132px; box-shadow:0 8px 22px #2923440a; }
.kpi-label { color:#85849a; font-size:11px; font-weight:700; letter-spacing:.5px; }
.kpi-icon { float:right; color:#9a7b3f; font-size:19px; }
.kpi-value { color:#202541; font-family:'Cinzel',serif; font-size:27px; font-weight:800; margin-top:16px; }
.kpi-note { color:#9a9aab; font-size:10px; margin-top:2px; }
.section-heading { font-family:'Cinzel',serif; font-size:18px; font-weight:800; color:#252945; margin:28px 0 5px; }
.section-note { color:#9291a3; font-size:11px; margin:0 0 13px; }
div[data-testid="stDataFrame"], div[data-testid="stPlotlyChart"] { border-radius:15px; }
.stButton button { background:linear-gradient(110deg,#b69a5d,#806b9f); color:white; border:0; border-radius:11px; font-weight:800; min-height:44px; }
.stButton button:hover { color:white; border:0; filter:brightness(1.08); transform:translateY(-1px); }
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]>div { border-radius:10px; }
.result { background:linear-gradient(120deg,#171b35,#484269); border:1px solid #bca66d; border-radius:20px; color:white; padding:28px; text-align:center; box-shadow:0 12px 30px #22213b20; }
.result .small { color:#e8d39a; font-size:10px; letter-spacing:3px; }
.result .big { color:white; font-family:'Cinzel',serif; font-size:38px; font-weight:800; margin:10px 0; }
.footer { border-top:1px solid #e4dfeb; margin-top:42px; padding-top:18px; text-align:center; color:#9995a8; font-size:10px; letter-spacing:2px; }
</style>
""", unsafe_allow_html=True)

# -------------------- DATA --------------------
@st.cache_data
def load_data():
    data = pd.read_csv("Mall_Customers.csv")
    return data.rename(columns={
        "Annual Income (k$)": "Income",
        "Spending Score (1-100)": "Score"
    })

try:
    df = load_data()
except FileNotFoundError:
    st.error("Mall_Customers.csv was not found. Keep it in the same GitHub folder as app.py.")
    st.stop()

required = {"CustomerID", "Gender", "Age", "Income", "Score"}
if not required.issubset(df.columns):
    st.error("The dataset is missing one or more required columns: CustomerID, Gender, Age, Income, Score.")
    st.stop()

X = df[["Income", "Score"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">✦ ✧ ✦</div>
      <div class="brand-name">PHANTASIA</div>
      <div class="brand-caption">CELESTIAL CUSTOMER INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='font-size:10px;color:#b6bad4;letter-spacing:2px;margin-bottom:10px;'>NAVIGATION</div>", unsafe_allow_html=True)
    menu = st.radio("Navigation", ["Overview", "Customer Dataset", "Data Exploration", "Cluster Analysis", "Segment Prediction"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("<div style='font-size:10px;color:#b6bad4;letter-spacing:2px;'>MODEL CONFIGURATION</div>", unsafe_allow_html=True)
    k = st.slider("Number of Clusters", 2, 10, 5)
    st.markdown("---")
    st.markdown("""
    <div style="font-size:10px;line-height:2;color:#b6bad4;">
      <b style="color:#f0d99d;letter-spacing:1px;">PROJECT ARCHIVE</b><br>
      Dataset · Mall Customers<br>
      Features · Income / Spending<br>
      Models · K-Means / Agglomerative<br>
      Theme · Celestial / Phainon
    </div>
    """, unsafe_allow_html=True)

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df["KMeans"] = kmeans.fit_predict(X_scaled)
agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
df["Agglomerative"] = agg.fit_predict(X_scaled)

# -------------------- HELPERS --------------------
def header(label, title, subtitle):
    st.markdown(f"<div class='eyebrow'>{label}</div><div class='page-title'>{title}</div><div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)

def hero(title, desc, image=True):
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown(f"""<div class="hero"><div class="hero-kicker">✦ CELESTIAL CUSTOMER INTELLIGENCE ✦</div><h2>{title}</h2><p>{desc}</p><div class="hero-note">DISCOVER PATTERNS · REVEAL SEGMENTS · FIND INSIGHTS</div></div>""", unsafe_allow_html=True)
    with right:
        img = Path("assets/phainon.png")
        if image and img.exists():
            st.markdown("<div class='phainon-frame'>", unsafe_allow_html=True)
            st.image(str(img), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        elif image:
            st.info("Add the generated character image to `assets/phainon.png` in your GitHub repository.")

def section(title, subtitle=None):
    st.markdown(f"<div class='section-heading'>✧ {title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-note'>{subtitle}</div>", unsafe_allow_html=True)

def metric(label, value, icon, note):
    st.markdown(f"""<div class="kpi"><span class="kpi-icon">{icon}</span><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

def style_plot(fig, height=420):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.75)",
        font=dict(family="DM Sans", color="#77788f", size=11),
        margin=dict(l=20,r=20,t=55,b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        title_font=dict(family="Cinzel", size=16, color="#282b49"))
    fig.update_xaxes(showgrid=True, gridcolor="#ece9f1", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#ece9f1", zeroline=False)
    return fig

# -------------------- PAGES --------------------
if menu == "Overview":
    header("DASHBOARD / OVERVIEW", "The Customer Constellation", "A visual command center for discovering customer demographics, spending behavior and hidden segments.")
    hero("Every Customer Has a Story.", "Explore the patterns behind customer income and spending. Let the data reveal distinct groups and turn observations into smarter decisions.")
    section("Intelligence at a Glance", "A quick summary of the customer universe.")
    c1,c2,c3,c4 = st.columns(4)
    with c1: metric("TOTAL CUSTOMERS", f"{len(df):,}", "♙", "Customer records")
    with c2: metric("AVERAGE INCOME", f"${df.Income.mean():.1f}K", "◇", "Annual income")
    with c3: metric("AVG. SPENDING SCORE", f"{df.Score.mean():.1f}", "✧", "Spending behavior")
    with c4: metric("ACTIVE SEGMENTS", str(k), "✦", "Current cluster setting")
    section("The Spending Galaxy", "Each point represents one customer, positioned by income and spending score.")
    left,right = st.columns([1.55,1])
    with left:
        fig=px.scatter(df,x="Income",y="Score",color="KMeans",hover_data=["CustomerID","Gender","Age"],color_discrete_sequence=["#7669a8","#d1ad63","#6c9d9a","#c47e91","#718bb8","#9b83ad","#b5a06d","#7c9eaa","#bd8b65","#8c8cbd"],title="Income vs. Spending Behavior")
        fig.update_traces(marker=dict(size=11,opacity=.85,line=dict(width=1,color="white")))
        st.plotly_chart(style_plot(fig,430),use_container_width=True)
    with right:
        gender=df.Gender.value_counts().reset_index(); gender.columns=["Gender","Customers"]
        fig=px.pie(gender,names="Gender",values="Customers",hole=.68,color="Gender",color_discrete_map={"Male":"#8b80b8","Female":"#d5b76f"},title="Customer Demographics")
        fig.update_traces(textinfo="percent+label",textfont_size=11)
        st.plotly_chart(style_plot(fig,430),use_container_width=True)
    section("Customer Profile", "Distribution across the three numerical attributes.")
    cols=st.columns(3)
    for col,var in zip(cols,["Age","Income","Score"]):
        with col:
            fig=px.histogram(df,x=var,nbins=20,title=f"{var} Distribution",color_discrete_sequence=["#9b8dbb"])
            st.plotly_chart(style_plot(fig,280),use_container_width=True)

elif menu == "Customer Dataset":
    header("DATA MANAGEMENT / ARCHIVE","Customer Records","Search, filter and inspect the original customer database.")
    section("Dataset Overview")
    a,b,c=st.columns(3)
    with a: metric("OBSERVATIONS",len(df),"▤","Total records")
    with b: metric("VARIABLES",5,"▧","Original attributes")
    with c: metric("MISSING VALUES",int(df.isnull().sum().sum()),"⌕","Missing entries")
    section("Explore the Archive")
    search=st.text_input("Search Customer ID",placeholder="Enter a customer ID...")
    gender=st.selectbox("Filter by Gender",["All","Male","Female"])
    view=df[["CustomerID","Gender","Age","Income","Score"]].copy()
    if search: view=view[view.CustomerID.astype(str).str.contains(search,case=False)]
    if gender!="All": view=view[view.Gender==gender]
    st.caption(f"Showing {len(view)} customer records.")
    st.dataframe(view,use_container_width=True,hide_index=True,height=420)
    st.download_button("✧ Download Filtered Dataset",view.to_csv(index=False).encode("utf-8"),"customer_dataset.csv","text/csv")
    section("Descriptive Statistics")
    st.dataframe(df[["Age","Income","Score"]].describe().round(2),use_container_width=True)

elif menu == "Data Exploration":
    header("EXPLORATION / VISUALIZATION","Read Between the Stars","Investigate distributions, relationships and correlations in customer attributes.")
    section("Variable Distribution")
    variable=st.selectbox("Choose a variable",["Age","Income","Score"])
    left,right=st.columns([1.5,1])
    with left:
        fig=px.histogram(df,x=variable,nbins=25,marginal="box",title=f"Distribution of {variable}",color_discrete_sequence=["#8d80b8"])
        st.plotly_chart(style_plot(fig,410),use_container_width=True)
    with right:
        metric("MEAN",f"{df[variable].mean():.2f}","μ",f"Average {variable.lower()}")
        st.markdown("")
        metric("MEDIAN",f"{df[variable].median():.2f}","◉",f"Median {variable.lower()}")
        st.markdown("")
        metric("STANDARD DEVIATION",f"{df[variable].std():.2f}","σ","Data variability")
    section("Income & Spending Relationship")
    fig=px.scatter(df,x="Income",y="Score",color="Gender",size="Age",hover_name="CustomerID",color_discrete_map={"Male":"#8b80b8","Female":"#d2b36d"},title="Customer Income and Spending Patterns")
    st.plotly_chart(style_plot(fig,470),use_container_width=True)
    section("Correlation Matrix")
    fig=px.imshow(df[["Age","Income","Score"]].corr(),text_auto=".2f",color_continuous_scale="Purples",aspect="auto",title="Feature Correlation Heatmap")
    st.plotly_chart(style_plot(fig,350),use_container_width=True)

elif menu == "Cluster Analysis":
    header("MACHINE LEARNING / CLUSTERING","Map the Customer Universe","Compare unsupervised learning algorithms and evaluate their segmentation performance.")
    method=st.selectbox("Select Clustering Algorithm",["KMeans","Agglomerative"])
    labels=df[method]
    sil=silhouette_score(X_scaled,labels); db=davies_bouldin_score(X_scaled,labels); ch=calinski_harabasz_score(X_scaled,labels)
    section("Model Performance")
    a,b,c=st.columns(3)
    with a: metric("SILHOUETTE SCORE",f"{sil:.3f}","✧","Higher is better")
    with b: metric("DAVIES-BOULDIN",f"{db:.3f}","◇","Lower is better")
    with c: metric("CALINSKI-HARABASZ",f"{ch:.2f}","↗","Higher is better")
    section("Segmentation Map")
    plot=df.copy(); plot["Cluster"]=labels.astype(str)
    palette=["#8b80b8","#d2b36d","#6c9d9a","#c47e91","#718bb8","#9b83ad","#b5a06d","#7c9eaa","#bd8b65","#8c8cbd"]
    fig=px.scatter(plot,x="Income",y="Score",color="Cluster",hover_data=["CustomerID","Age","Gender"],color_discrete_sequence=palette,title=f"{method} Customer Segments")
    fig.update_traces(marker=dict(size=11,opacity=.85,line=dict(width=1,color="white")))
    st.plotly_chart(style_plot(fig,490),use_container_width=True)
    section("Algorithm Comparison")
    comparison=pd.DataFrame({"Algorithm":["K-Means","Agglomerative"],"Silhouette Score":[silhouette_score(X_scaled,df.KMeans),silhouette_score(X_scaled,df.Agglomerative)],"Davies-Bouldin Index":[davies_bouldin_score(X_scaled,df.KMeans),davies_bouldin_score(X_scaled,df.Agglomerative)],"Calinski-Harabasz":[calinski_harabasz_score(X_scaled,df.KMeans),calinski_harabasz_score(X_scaled,df.Agglomerative)]})
    st.dataframe(comparison.round(4),use_container_width=True,hide_index=True)
    st.caption("Silhouette and Calinski-Harabasz: higher is better. Davies-Bouldin: lower is better.")
    section("Cluster Characteristics")
    summary=df.groupby(method).agg(Customers=("CustomerID","count"),Average_Age=("Age","mean"),Average_Income=("Income","mean"),Average_Spending=("Score","mean")).round(2)
    st.dataframe(summary,use_container_width=True)
    fig=px.bar(summary.reset_index(),x=method,y=["Average_Income","Average_Spending"],barmode="group",title="Average Cluster Characteristics",color_discrete_sequence=["#8b80b8","#d2b36d"])
    st.plotly_chart(style_plot(fig,370),use_container_width=True)

elif menu == "Segment Prediction":
    header("PREDICTIVE ANALYTICS / SEGMENT","A New Star Enters","Estimate which K-Means segment best matches a new customer's income and spending behavior.")
    hero("Find Their Place in the Galaxy.", "Enter the customer's profile. The trained K-Means model will compare it with existing customer patterns and assign a segment.")
    section("Customer Profile Input")
    left,right=st.columns(2)
    with left:
        income=st.number_input("Annual Income (k$)",min_value=0,max_value=200,value=60,step=1)
    with right:
        spending=st.number_input("Spending Score (1-100)",min_value=1,max_value=100,value=50,step=1)
    if st.button("✦ ANALYZE CUSTOMER",use_container_width=True):
        prediction=int(kmeans.predict(scaler.transform([[income,spending]]))[0])
        cluster=df[df.KMeans==prediction]
        avg=cluster[["Age","Income","Score"]].mean()
        st.markdown(f"""<div class="result"><div class="small">✦ PREDICTION RESULT ✦</div><div class="big">CLUSTER {prediction}</div><div>Customer assigned to the closest K-Means segment</div></div>""",unsafe_allow_html=True)
        section("Segment Profile")
        a,b,c=st.columns(3)
        with a: metric("AVERAGE AGE",f"{avg.Age:.1f}","♙","Years")
        with b: metric("AVERAGE INCOME",f"${avg.Income:.1f}K","◇","Annual income")
        with c: metric("AVERAGE SPENDING",f"{avg.Score:.1f}","✧","Spending score")
        st.info(f"This segment contains {len(cluster)} customers in the original dataset.")
        section("Customer Position on the Segmentation Map")
        fig=px.scatter(df,x="Income",y="Score",color="KMeans",color_discrete_sequence=["#8b80b8","#d2b36d","#6c9d9a","#c47e91","#718bb8","#9b83ad","#b5a06d","#7c9eaa","#bd8b65","#8c8cbd"],hover_data=["CustomerID","Gender","Age"],title="New Customer Position")
        fig.add_trace(go.Scatter(x=[income],y=[spending],mode="markers",name="New Customer",marker=dict(color="#d2a94e",size=21,symbol="star",line=dict(color="#282541",width=2))))
        st.plotly_chart(style_plot(fig,460),use_container_width=True)

st.markdown("""<div class="footer">✦ PHANTASIA · CUSTOMER INTELLIGENCE ✦<br><br>CUSTOMER SEGMENTATION · K-MEANS · AGGLOMERATIVE CLUSTERING</div>""",unsafe_allow_html=True)
