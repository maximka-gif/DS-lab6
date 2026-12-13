import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sns.set_style('whitegrid')


def load_data(red_path: str, white_path: str) -> pd.DataFrame:
    """
    Loading and merging red and white wine datasets.

    Note: Don't forget to add the 'type' attribute.
    """
    red_df = pd.read_csv(red_path, sep=None, engine='python')
    white_df = pd.read_csv(white_path, sep=None, engine='python')

    red_df['type'] = 'red'
    white_df['type'] = 'white'

    data = pd.concat([red_df, white_df], ignore_index=True).dropna()
    return data


def remove_outliers(df: pd.DataFrame, features) -> pd.DataFrame:
    """Removing outliers from a dataset using the IQR method."""
    df_clean = df.copy()
    cols = features.columns if isinstance(features, pd.DataFrame) else list(features)

    mask = pd.Series(True, index=df_clean.index)
    for col in cols:
        if col in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[col]):
            q1 = df_clean[col].quantile(0.25)
            q3 = df_clean[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask &= (df_clean[col] >= lower) & (df_clean[col] <= upper)

    return df_clean[mask].reset_index(drop=True)


def encode_categorical_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Encoding of categorical variables."""
    data_encoded = data.copy()
    if 'type' in data_encoded.columns:
        data_encoded = pd.get_dummies(data_encoded, columns=['type'], drop_first=True, dtype=int)
    return data_encoded


def scale_features(
    X_train: pd.DataFrame
) -> np.ndarray:
    """Standartization (scaling) of features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    return X_train_scaled


def apply_pca(X: pd.DataFrame) -> np.ndarray:
    """
    Application of the principal component analysis (PCA) method.
    """
    X_scaled = scale_features(X)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca


def perform_clustering(X_pca: np.ndarray) -> dict[str, float | np.ndarray]:
    """Performing clustering based on PCA results."""
    best_score = -1.0
    best_labels = None

    for k in range(2, 5):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_pca)
        score = float(silhouette_score(X_pca, labels))
        if score > best_score:
            best_score = score
            best_labels = labels

    results = {'labels': best_labels, 'silhouette_score': best_score}
    return results


def main():
    # Loading data
    data = load_data('winequality-red.csv', 'winequality-white.csv')

    # Removing outliers
    features = data.columns[:-2]  # Without 'quality' and 'type'
    data = remove_outliers(data, features)

    # Encoding categorical variables
    data = encode_categorical_variables(data)

    # Unsupervised learning task
    X_features = data.drop(['quality'], axis=1)
    X_pca = apply_pca(X_features)
    clustering_results = perform_clustering(X_pca)
    print("\nClustering Results:")
    print(f"Silhouette coefficient: {clustering_results['silhouette_score']:.4f}")

    # Visualization of clusters
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_pca[:, 0],
                    y=X_pca[:, 1],
                    hue=clustering_results['labels'],
                    palette='viridis')
    plt.title('K-means Clustering')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.show()


if __name__ == "__main__":
    main()
