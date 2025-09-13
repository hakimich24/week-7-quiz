# iris_analysis.py

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset with error handling
try:
    df = sns.load_dataset("iris")
    print("Dataset loaded successfully.\n")
except Exception as e:
    print("Failed to load dataset:", e)
    exit()

# Display first few rows
print("First 5 rows:\n", df.head())

# Check data types and missing values
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# Basic statistics
print("\nDescriptive Statistics:\n", df.describe())

# Grouping by species and getting mean
grouped = df.groupby("species").mean(numeric_only=True)
print("\nMean values by species:\n", grouped)

# Example finding
max_petal_length_species = grouped['petal_length'].idxmax()
print(f"\nSpecies with longest average petal length: {max_petal_length_species}")

# ------------ Visualization Section ------------

# Line Plot: Sepal Length over index (simulated time)
plt.figure(figsize=(8, 4))
plt.plot(df.index, df['sepal_length'], label="Sepal Length", color='blue')
plt.title("Sepal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Bar Chart: Average Petal Length by Species
plt.figure(figsize=(6, 4))
sns.barplot(x=grouped.index, y=grouped['petal_length'], palette='viridis')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.tight_layout()
plt.show()

# Histogram: Sepal Width
plt.figure(figsize=(6, 4))
plt.hist(df['sepal_width'], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Scatter Plot: Sepal Length vs Petal Length
plt.figure(figsize=(6, 4))
sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species')
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.show()

# ------------ End of Script -----------#
