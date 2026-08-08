# TikTok Addiction Expert System (Mamdani Fuzzy Logic)

AeroMarine AI is an advanced predictive maintenance system developed to analyze multivariate sensor telemetry data from marine gas turbines. By leveraging unsupervised machine learning, this system autonomously identifies operational anomalies, enabling early maintenance intervention to mitigate the risk of catastrophic mechanical failure and minimize unexpected downtime at sea.

---

## Tech Stack & Tools
- **Language**: Python
- **Libraries**: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
- **Environment:** Google Colab
- **Methods** Unsupervised Anomaly Detection (Isolation Forest, Local Outlier Factor)

---

## Dataset & System Parameters

The system evaluates turbine health based on multivariate sensor inputs, processing 11,934 total data instances collected from industrial marine gas turbine telemetry sourced from the [Kaggle Marine Gas Turbine Dataset](https://www.kaggle.com/datasets/thedevastator/improving-naval-vessel-condition-through-machine). The analysis successfully maps the operational landscape into 11,337 normal operational instances and isolates 597 detected anomalies, accounting for approximately 5% of the total dataset.

## Exploratory Data Analysis (EDA)
The initial analysis provides insights into sensor distributions and inter-variable relationships to ensure data quality before model training.

- **Feature Distributions (Histogram)**
  ![Feature Distributions](assets/distributions.png)
- **Correlation Heatmap**
  ![Correlation Heatmap](assets/correlation_heatmap.png)
- **Outlier Detection (Boxplots)**
  ![Boxplot Analysis](assets/boxplot.png)

---

## Anomaly Detection Models
The system benchmarks two high-performance unsupervised algorithms to differentiate between normal operating conditions and behavioral outliers:

- **Isolation Forest Result**
  ![Isolation Forest](assets/iforest_result.png)
  
- **Local Outlier Factor Result**
  ![LOF Result](assets/lof_result.png)

---

## Repository Structure

The following is the application interface when running, including the analytical chart for influencing factors:
- `anomaly-detection.ipynb` - Contains the main analysis pipeline and model implementation.
- `assets/` - Contains visualization files used for analytical reporting.

---

## How to Run
1. Clone or download this repository into your local machine or Google Drive.
2. Upload the .ipynb file to Google Colab or open it in Jupyter Notebook.
3. Download the dataset from the Kaggle Marine Gas Turbine Dataset, ensure it is accessible, and run the cells sequentially to reproduce the anomaly detection results.
