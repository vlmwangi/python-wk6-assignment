import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    print("=== Data Analysis and Visualization Assignment ===")

    # Task 1: Load and Explore
    try:
        # Load the iris dataset from sklearn, convert to DataFrame
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['species'] = iris.target_names[iris.target]  # add species column

        print("\n--- First 5 Rows of the Dataset ---")
        print(df.head())

        print("\n--- Dataset Info ---")
        print(df.info())

        print("\n--- Checking Missing Values ---")
        print(df.isnull().sum())

        # Cleaning step (no missing values in iris, but in general we handle it)
        df = df.dropna()  # or df.fillna(method="ffill")

    except FileNotFoundError:
        print("Error: Dataset file not found. Please check the path.")
        return
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        return


    # Task 2: Basic Data Analysis
    print("\n--- Basic Statistics ---")
    print(df.describe())

    # Grouping example: average sepal length per species
    species_mean = df.groupby("species")["sepal length (cm)"].mean()
    print("\n--- Average Sepal Length by Species ---")
    print(species_mean)

    # Observation example
    print("\nObservation: Iris-virginica tends to have the highest average sepal length.")


    # Task 3: Data Visualization
    # Line chart (not time series in iris, so we’ll simulate by index)
    plt.figure(figsize=(8, 5))
    plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
    plt.title("Line Chart: Sepal Length Across Samples")
    plt.xlabel("Sample Index")
    plt.ylabel("Sepal Length (cm)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Bar chart: average sepal length per species
    plt.figure(figsize=(8, 5))
    species_mean.plot(kind="bar", color=["skyblue", "orange", "green"])
    plt.title("Bar Chart: Average Sepal Length by Species")
    plt.xlabel("Species")
    plt.ylabel("Average Sepal Length (cm)")
    plt.tight_layout()
    plt.show()

    # Histogram: distribution of petal length
    plt.figure(figsize=(8, 5))
    plt.hist(df["petal length (cm)"], bins=20, color="purple", alpha=0.7)
    plt.title("Histogram: Distribution of Petal Length")
    plt.xlabel("Petal Length (cm)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

    # Scatter plot: sepal length vs petal length
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", hue="species", palette="deep")
    plt.title("Scatter Plot: Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend(title="Species")
    plt.tight_layout()
    plt.show()

    print("\nAnalysis complete. Visualizations displayed successfully.")

if __name__ == "__main__":
    main()
