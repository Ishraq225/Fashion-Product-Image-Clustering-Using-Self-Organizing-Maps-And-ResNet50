# Fashion Product Image Clustering Using SOM, ResNet50, K-Means & GMM

An unsupervised machine learning project that explores visual patterns in fashion product images using deep learning-based feature extraction and clustering algorithms.

The project uses **ResNet50** to extract image features and compares three unsupervised learning approaches: **Self-Organizing Maps (SOM), K-Means, and Gaussian Mixture Models (GMM)** to discover similarities and patterns among fashion products.

## Project Overview

Fashion product datasets contain images from different clothing and footwear categories. Manually organizing large collections can be challenging.

This project explores how unsupervised machine learning can automatically group visually similar fashion products without using category labels during the clustering process.

The extracted clusters are evaluated against the actual category labels to understand how effectively each algorithm discovers meaningful visual groupings.

## Objectives

- Extract meaningful visual features from fashion product images using ResNet50.
- Apply dimensionality reduction to prepare features for clustering.
- Implement Self-Organizing Maps (SOM), K-Means, and Gaussian Mixture Models.
- Compare clustering performance across different numbers of clusters.
- Evaluate clustering quality using multiple performance metrics.
- Visualize cluster assignments and analyze the categories represented within each cluster.

## Project Workflow

1. **Image Loading:** Load fashion product images and their corresponding metadata.
2. **Feature Extraction:** Use pretrained ResNet50 to extract high-dimensional image representations.
3. **Feature Preprocessing:** Apply feature scaling and PCA to reduce dimensionality.
4. **Clustering:** Apply SOM, K-Means, and GMM to group visually similar products.
5. **Evaluation:** Compare the algorithms using internal and external clustering metrics.
6. **Visualization:** Examine cluster distributions, sample images, and category-level patterns.

## Algorithms Implemented

### 1. Self-Organizing Maps (SOM)

SOM is an unsupervised neural network that maps high-dimensional data onto a lower-dimensional grid while preserving neighborhood relationships.

Different SOM grid configurations are explored:

- 5 × 5 (25 neurons)
- 10 × 10 (100 neurons)
- 15 × 15 (225 neurons)

### 2. K-Means Clustering

K-Means partitions the extracted feature vectors into clusters by minimizing the distance between data points and their assigned cluster centroids.

Configurations:
- K = 25
- K = 100
- K = 225

### 3. Gaussian Mixture Model (GMM)

GMM uses probabilistic distributions to model data as a mixture of multiple Gaussian components.

It assigns each image to the component with the highest probability.

Configurations:
- 25 components
- 100 components
- 225 components

## Evaluation Metrics

The algorithms are compared using the following metrics:

| Metric | Purpose | Better Result |
|---|---|---|
| Silhouette Score | Measures cluster separation and cohesion | Higher |
| Davies-Bouldin Index | Measures similarity between clusters | Lower |
| Calinski-Harabasz Score | Evaluates cluster compactness and separation | Higher |
| Normalized Mutual Information (NMI) | Measures agreement with actual labels | Higher |
| Adjusted Rand Index (ARI) | Measures similarity between predicted clusters and actual labels | Higher |
| Cluster Purity | Measures the dominant category within each cluster | Higher |
| Training Time | Measures computational efficiency | Lower |

## Experimental Results

The initial experiments indicate that:

- K-Means achieved the strongest overall internal clustering scores across the tested configurations.
- K-Means also achieved the highest NMI scores.
- SOM achieved higher ARI scores than K-Means and GMM at the 10 × 10 and 15 × 15 configurations.
- SOM was faster in the 5 × 5 and 10 × 10 experiments.
- GMM produced several highly category-concentrated clusters but required more training time.

These findings demonstrate that clustering performance depends on the evaluation metric and algorithm configuration.

## Visualizations

The project includes or explores the following visual analyses:

- Fashion product image samples.
- Cluster-wise image visualization.
- Category distribution within clusters.
- Cluster purity comparison.
- PCA-based 2D cluster visualization.
- Cluster size distribution.
- SOM U-Matrix visualization.

These visualizations help interpret the clusters beyond numerical evaluation scores.

## Technologies & Libraries

- **Programming Language:** Python
- **Deep Learning:** TensorFlow / Keras, ResNet50
- **Machine Learning:** Scikit-learn
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Image Processing:** PIL (Pillow)
- **Development Environment:** Jupyter Notebook / Google Colab

## Repository Structure

```text
Fashion-Product-Image-Clustering-Using-Self-Organizing-Maps-And-ResNet50/
│
├── Fashion_SOM_Clustering.ipynb
├── Fashion_SOM_Clustering_Report.pdf
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Ishraq225/Fashion-Product-Image-Clustering-Using-Self-Organizing-Maps-And-ResNet50.git
```

### 2. Navigate to the project directory

```bash
cd Fashion-Product-Image-Clustering-Using-Self-Organizing-Maps-And-ResNet50
```

### 3. Install the required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn pillow tensorflow
```

Install any additional SOM-related dependencies required by the notebook.

### 4. Open the notebook

```bash
jupyter notebook Fashion_SOM_Clustering.ipynb
```

Alternatively, upload the notebook to Google Colab.

### 5. Configure the dataset

The notebook requires the original fashion product image dataset and its metadata, including image paths and category labels.

Update the dataset paths in the notebook to match your local or Google Drive directory structure.

**Note:** The dataset images are not included in this repository. You must obtain the dataset separately before running the complete pipeline.

## Key Learning Outcomes

Through this project, I explored:

- Deep learning-based image feature extraction.
- Unsupervised machine learning techniques.
- Dimensionality reduction using PCA.
- Neural network-based topological mapping.
- Probabilistic and centroid-based clustering.
- Comparative evaluation of clustering algorithms.
- Visual interpretation of high-dimensional image data.

## Future Improvements

- Experiment with alternative pretrained CNN architectures.
- Optimize SOM hyperparameters and grid configurations.
- Explore different GMM covariance structures.
- Implement t-SNE or UMAP for additional visualization.
- Develop an interactive interface for exploring image clusters.
- Evaluate clustering performance on larger and more diverse fashion datasets.

## Author

**Ishraq Sajid**

BS Artificial Intelligence

GitHub: [Ishraq225](https://github.com/Ishraq225)

---

*This project was developed as an exploration of unsupervised learning, deep feature extraction, and comparative clustering techniques for fashion product image analysis.*
