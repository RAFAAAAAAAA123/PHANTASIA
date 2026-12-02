import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

st.set_page_config(page_title='Segmentasi Pelanggan Mall', layout='wide')
st.title('Segmentasi Pelanggan Mall')
st.write('Clustering pelanggan pakai K-Means dan Agglomerative Clustering berdasarkan Annual Income dan Spending Score.')

df = pd.read_csv('Mall_Customers.csv')
df = df.rename(columns={'Annual Income (k$)': 'Income', 'Spending Score (1-100)': 'Score'})

X = df[['Income', 'Score']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

menu = st.sidebar.radio('Menu', ['Dataset', 'Visualisasi', 'Clustering', 'Prediksi Segmen'])
k = st.sidebar.slider('Jumlah cluster', 2, 10, 5)

kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df['KMeans'] = kmeans.fit_predict(X_scaled)
agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
df['Agglomerative'] = agg.fit_predict(X_scaled)

if menu == 'Dataset':
    st.subheader('Data Pelanggan')
    st.dataframe(df[['CustomerID', 'Gender', 'Age', 'Income', 'Score']])
    st.subheader('Statistik Deskriptif')
    st.dataframe(df[['Age', 'Income', 'Score']].describe())

elif menu == 'Visualisasi':
    col = st.selectbox('Pilih variabel', ['Age', 'Income', 'Score'])
    fig, ax = plt.subplots()
    sns.histplot(df[col], kde=True, ax=ax)
    st.pyplot(fig)

    fig2, ax2 = plt.subplots()
    sns.scatterplot(x='Income', y='Score', hue='Gender', data=df, ax=ax2)
    st.pyplot(fig2)

    fig3, ax3 = plt.subplots()
    sns.heatmap(df[['Age', 'Income', 'Score']].corr(), annot=True, cmap='coolwarm', ax=ax3)
    st.pyplot(fig3)

elif menu == 'Clustering':
    metode = st.selectbox('Pilih metode', ['KMeans', 'Agglomerative'])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x='Income', y='Score', hue=metode, data=df, palette='Set1', ax=ax)
    st.pyplot(fig)

    st.subheader('Evaluasi')
    ev = pd.DataFrame({
        'Metode': ['KMeans', 'Agglomerative'],
        'Silhouette': [silhouette_score(X_scaled, df['KMeans']), silhouette_score(X_scaled, df['Agglomerative'])],
        'Davies-Bouldin': [davies_bouldin_score(X_scaled, df['KMeans']), davies_bouldin_score(X_scaled, df['Agglomerative'])],
        'Calinski-Harabasz': [calinski_harabasz_score(X_scaled, df['KMeans']), calinski_harabasz_score(X_scaled, df['Agglomerative'])]
    })
    st.dataframe(ev)

    st.subheader('Rata-rata tiap Cluster')
    st.dataframe(df.groupby(metode)[['Age', 'Income', 'Score']].mean().round(2))

else:
    st.subheader('Prediksi Segmen Pelanggan Baru (K-Means)')
    inc = st.number_input('Annual Income (k$)', 0, 200, 60)
    sc = st.number_input('Spending Score (1-100)', 1, 100, 50)
    if st.button('Prediksi'):
        hasil = kmeans.predict(scaler.transform([[inc, sc]]))[0]
        st.success(f'Pelanggan masuk ke cluster {hasil}')
        rata = df[df['KMeans'] == hasil][['Age', 'Income', 'Score']].mean().round(2)
        st.write('Rata-rata karakteristik cluster ini:')
        st.write(rata)
