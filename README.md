<div align="center">

# 🌿 Customer Segmentation System

### Intelligent Customer Segmentation & Analytics System

*Turn raw customer data into clear segments and practical marketing actions.*

![Python](https://img.shields.io/badge/Python-3.10+-087443?style=for-the-badge&logo=python&logoColor=white)
![CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-16A36A?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F59E0B?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/DB-SQLite-1F2937?style=for-the-badge&logo=sqlite&logoColor=white)

[✨ Features](#features) • [🚀 Quick Start](#start) • [🧠 Algorithms](#ml) • [🛠️ Help](#help)

</div>

---

## 🔄 How It Works

```mermaid
flowchart LR
    A[📂 Load data] --> B[🧹 Clean]
    B --> C[🎯 Select features]
    C --> D[🧠 Cluster]
    D --> E[👥 Profile segments]
    E --> F[📊 Analyze and export]
```

<a id="features"></a>

## ✨ Key Features
- CSV and Excel upload, with search, sorting and pagination
- Data quality summary and cleaning (duplicates, missing and invalid values)
- K-Means, Hierarchical and DBSCAN clustering
- Algorithm comparison, elbow and silhouette analysis
- Automatic segment profiles and marketing strategies
- Customer add, edit, delete, filtering and profile pop-ups
- Dashboard and segment analytics charts
- PDF, Excel and CSV export
- SQLite storage and saved models

## 🧰 Technology Stack
Python 3.10+, CustomTkinter, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, SQLite, OpenPyXL, ReportLab, Joblib.

<a id="ml"></a>

## 🧠 Machine Learning
| Algorithm | Settings | Notes |
|---|---|---|
| K-Means | Clusters, seed, iterations | Reports inertia |
| Hierarchical | Clusters, linkage | Up to 20,000 rows |
| DBSCAN | Epsilon, minimum samples | Marks outliers as noise; up to 20,000 rows |

Numeric features are median-imputed and standardized. Categorical features are one-hot encoded. PCA is used for the 2D cluster chart.

**Metrics:** Silhouette (higher is better), Davies-Bouldin (lower is better) and Calinski-Harabasz (higher is better). These measure cluster quality, not accuracy.

When a saved model is applied to data, each customer joins the nearest segment centre. For Hierarchical and DBSCAN this is an approximation.

## 🗂️ Project Structure
```
CustomerSegAI/
├── main.py            # User interface
├── core.py            # Data, ML, database and exports
├── requirements.txt
├── README.md
├── data/              # customers.db (created on first run)
└── models/            # Saved models (created on first run)
```

<a id="start"></a>

## 🚀 Installation and Running (Windows)
Unzip the project, open a terminal in the `CustomerSegAI` folder and run:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## 📋 Dataset Format
Use `.csv`, `.xlsx` or `.xls` with a header row, at least two columns and one customer per row. Clustering needs at least 3 distinct records.

| Column | Example |
|---|---|
| CustomerID | SYN0001 |
| Gender | Female |
| Age | 38 |
| Annual Income | 99814 |
| Spending Score | 87 |
| Purchase Frequency | 29 |
| Total Purchase Amount | 5920.17 |

Not every column is required. Customer Lifetime Value and Recency are also recognized.

The built-in sample data is **synthetic** and does not describe real people.

## 🎯 How to Segment Customers
1. On the **Dashboard**, load the sample data or upload your own file.
2. On **Dataset**, check data quality and clean it if needed.
3. On **Segmentation**, select features and an algorithm, then set its parameters.
4. Click **Train**. Results and the model are saved automatically.
5. Review the profiles, then explore **Analytics** and **Customers**.

## 📤 Exporting Reports
Open **Reports** and choose:
- **PDF:** summary, algorithm, features, metrics, segments, strategies and charts
- **Excel:** customer records, segment summary and metrics
- **CSV:** all segmentation results

To export filtered customers or one segment, apply the filter on **Customers** and click **Export**.

<a id="help"></a>

## 🛠️ Troubleshooting
| Problem | Solution |
|---|---|
| `No module named ...` | Activate the virtual environment and reinstall the requirements |
| `No module named tkinter` | Reinstall Python with the tcl/tk option |
| DBSCAN marks everything as noise | Increase epsilon or lower minimum samples |
| Invalid cluster count | Use at least 2, and fewer than the number of distinct records |
| Other errors | Check `app.log` |

## ⚠️ Disclaimer
Segment names and recommendations come from simple rules applied to cluster averages. Review them before making business decisions, and handle real customer data according to applicable privacy laws. Load model files only from sources you trust.

---

## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>

