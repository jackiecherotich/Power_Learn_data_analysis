# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
# Task  1  Load and Explore Data sets
# Load Iris dataset from sklearn
iris = load_iris(as_frame=True)
df = iris.frame   # Converts to Pandas DataFrame

# Display the first 5 rows
print("=== First 5 Rows of the Dataset ===")
print(df.head())

# Check structure (data types + missing values)
print("\n=== Dataset Info ===")
print(df.info())

print("\n=== Missing Values ===")
print(df.isnull().sum())

# Example cleaning: Fill missing values if they existed (none in Iris, but shown for completeness)
df.fillna(df.mean(numeric_only=True), inplace=True)


#Task 2  Basic Data Analysis

# Basic statistics
print("\n=== Descriptive Statistics ===")
print(df.describe())

# Grouping: average petal length per species
print("\n=== Average Petal Length per Species ===")
print(df.groupby("target")["petal length (cm)"].mean())

# Identify patterns
print("\n=== Observations ===")
print("1. Iris-setosa generally has shorter petals compared to versicolor and virginica.")
print("2. Virginica species tends to have the largest petal length and width.")

# Task 3 Data Visualization
sns.set_style("whitegrid")
plt.figure(figsize=(12,8))

# 1. Line Chart (sepal length trend by index, grouped by species)
plt.subplot(2,2,1)
for species, data in df.groupby("target"):
    plt.plot(data.index, data["sepal length (cm)"], label=iris.target_names[species])
plt.title("Sepal Length Trend by Species")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()

# 2. Bar Chart (average petal length per species)
plt.subplot(2,2,2)
sns.barplot(x="target", y="petal length (cm)", data=df, estimator=np.mean, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Avg Petal Length (cm)")
plt.xticks(ticks=[0,1,2], labels=iris.target_names)

# 3. Histogram (distribution of sepal width)
plt.subplot(2,2,3)
sns.histplot(df["sepal width (cm)"], bins=20, kde=True, color="blue")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")

# 4. Scatter Plot (sepal length vs petal length)
plt.subplot(2,2,4)
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="target", palette="deep")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species", labels=iris.target_names)

plt.tight_layout()
plt.show()

