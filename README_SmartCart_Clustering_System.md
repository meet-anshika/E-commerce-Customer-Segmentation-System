# SmartCart Clustering System

An unsupervised machine learning project that segments e-commerce
customers into meaningful groups based on their demographics, purchasing
behaviour, and engagement patterns.

## Project Overview

SmartCart is an e-commerce platform with customer data covering
demographics, spending habits, purchase frequency, website activity, and
campaign response.

The project uses customer segmentation to identify groups with similar
behaviour. These insights can help a business understand its customers
better and plan more targeted marketing and retention strategies.

## Problem Statement

Using the same marketing strategy for every customer may lead to
ineffective campaigns and missed opportunities to engage high-value
customers.

The objective of this project is to analyse historical customer data,
discover behavioural patterns, and group customers into distinct
segments using unsupervised machine learning.

## Dataset

The notebook loads the dataset from `smartcart_customers.csv`.

-   **Initial records:** 2,240
-   **Initial features:** 22
-   **Records after outlier filtering:** 2,236
-   **Features after feature engineering and column selection:** 15
    before encoding

The dataset includes:

  -----------------------------------------------------------------------
  Category                            Example attributes
  ----------------------------------- -----------------------------------
  Customer demographics               Year of birth, education, marital
                                      status, income

  Household information               Number of children and teenagers

  Purchase spending                   Spending on wine, fruits, meat,
                                      fish, sweets, and gold products

  Purchase frequency                  Deal, web, catalogue, and store
                                      purchases

  Customer engagement                 Website visits, recency, campaign
                                      response, complaints

  Customer relationship               Customer enrolment date
  -----------------------------------------------------------------------

## Technologies Used

-   **Python**
-   **Pandas** -- data manipulation and preprocessing
-   **NumPy** -- numerical operations
-   **Matplotlib** -- data visualisation
-   **Seaborn** -- exploratory data analysis and visualisation
-   **Scikit-learn** -- preprocessing, PCA, and clustering
-   **Kneed** -- identification of the elbow point

## Project Workflow

### 1. Data Loading and Exploration

-   Loaded the customer dataset using Pandas.
-   Examined the dataset structure, sample records, and missing values.
-   Identified missing values in the `Income` column.

### 2. Data Preprocessing

-   Replaced missing `Income` values with the column median.
-   Removed selected original columns after creating derived features.
-   Filtered outliers using the conditions `Age < 90` and
    `Income < 600000`.
-   The dataset was reduced from 2,240 to 2,236 records.

### 3. Feature Engineering

Created the following features:

-   `Age` -- calculated using `2026 - Year_Birth`.
-   `Customer_Tenure_Days` -- number of days between the customer's
    enrolment date and the latest enrolment date in the dataset.
-   `Total_Spending` -- sum of spending across the six product
    categories.
-   `Total_Children` -- sum of children and teenagers in the household.
-   `Living_With` -- grouped marital-status values into `Alone` and
    `Partner`.
-   Standardised education categories into `Undergraduate`, `Graduate`,
    and `Postgraduate`.

### 4. Exploratory Data Analysis

-   Used pair plots to inspect relationships and potential outliers.
-   Created a correlation heatmap to examine relationships between
    numerical features.
-   Explored customer income and spending patterns.

### 5. Encoding and Feature Scaling

-   Applied **One-Hot Encoding** to the `Education` and `Living_With`
    categorical features.
-   Applied **StandardScaler** to standardise the numerical feature set.
-   Prepared 18 features for dimensionality reduction and clustering.

### 6. Dimensionality Reduction with PCA

-   Applied **Principal Component Analysis (PCA)** with three
    components.
-   Used the reduced three-dimensional representation for visualisation
    and clustering.
-   The first three components explained approximately **44.95%** of the
    variance in the scaled data.

### 7. Choosing the Number of Clusters

Used two approaches to evaluate the number of clusters:

-   **Elbow Method:** calculated within-cluster sum of squares (WCSS)
    for values of K from 1 to 10.
-   **Silhouette Score:** compared clustering scores for K values from 2
    to 10.

The `KneeLocator` identified **4 clusters** as the elbow point.

### 8. Clustering Algorithms

Implemented and compared:

-   **K-Means Clustering** with 4 clusters.
-   **Agglomerative Hierarchical Clustering** with 4 clusters and Ward
    linkage.

The notebook proceeds with Agglomerative Hierarchical Clustering for
cluster profiling. Its 3D scatter plot was visually interpreted as
showing better-separated clusters than the K-Means result.

### 9. Cluster Profiling and Analysis

Analysed the resulting four clusters using their average customer
attributes, including income, total spending, purchase frequency,
website visits, and campaign response.

The notebook's observations indicate broad patterns:

  -----------------------------------------------------------------------
  Cluster                             Observed profile
  ----------------------------------- -----------------------------------
  Cluster 0                           Lower-to-moderate income and lower
                                      spending; partner households

  Cluster 1                           Higher income and higher spending;
                                      partner households; stronger
                                      catalogue and store purchasing

  Cluster 2                           Lower income and lower spending;
                                      customers living alone

  Cluster 3                           Moderate-to-higher income and
                                      higher spending; customers living
                                      alone; highest average campaign
                                      response among the four clusters
  -----------------------------------------------------------------------

These are descriptive interpretations of the cluster averages, not fixed
customer labels.

## Key Results

-   Processed **2,240 customer records**, retaining **2,236** after
    outlier filtering.
-   Engineered customer age, tenure, total spending, and household-size
    features.
-   Encoded categorical features and standardised the data.
-   Reduced the feature space to three PCA components.
-   Identified **4 clusters** using the Elbow Method.
-   Implemented both K-Means and Agglomerative Hierarchical Clustering.
-   Used Agglomerative cluster labels for customer profiling.

## Business Applications

The customer segments can support:

-   More targeted marketing campaigns.
-   Personalised offers based on customer spending behaviour.
-   Better understanding of online, catalogue, and in-store purchasing
    patterns.
-   Identification of customer groups for engagement and retention
    initiatives.
-   Data-driven customer relationship strategies.

## How to Run the Project

### Prerequisites

Install Python and Jupyter Notebook, then install the required packages:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn kneed jupyter
```

### Run Locally

1.  Clone or download this repository.
2.  Place `smartcart_customers.csv` in the same directory as the
    notebook.
3.  Install the dependencies listed above.
4.  Open Jupyter Notebook:

``` bash
jupyter notebook
```

5.  Open `33.2 Smartcart Code.ipynb` and run the cells in order.

## Repository Structure

``` text
SmartCart-Clustering-System/
│
├── 33.2 Smartcart Code.ipynb
├── smartcart_customers.csv
└── README.md
```

Make sure the CSV filename matches the filename used in the notebook. If
you rename the notebook or dataset, update the corresponding paths.

## Future Improvements

-   Evaluate clustering quality with additional quantitative metrics.
-   Explore alternative clustering algorithms and parameter settings.
-   Create an interactive dashboard to explore customer segments.
-   Develop more detailed segment-level marketing recommendations.
-   Make the feature-engineering reference date configurable instead of
    hard-coding the year.

------------------------------------------------------------------------

**Project focus:** Exploratory Data Analysis \| Feature Engineering \|
PCA \| Unsupervised Machine Learning \| Customer Segmentation
