import pandas as pd
import matplotlib.pyplot as plt
import os

# Load advanced benchmark results
df = pd.read_csv(
    "results/advanced_benchmark_results.csv"
)

os.makedirs("results", exist_ok=True)

# Calculate average execution time
average = (
    df.groupby(["Image", "Method", "Workers"])
    ["Execution_Time"]
    .mean()
    .reset_index()
)

# Save average results
average.to_csv(
    "results/final_average_results.csv",
    index=False
)

# Get serial execution time for each image
serial = (
    average[average["Method"] == "Serial"]
    [["Image", "Execution_Time"]]
    .rename(columns={"Execution_Time": "Serial_Time"})
)

# Compare parallel configurations against serial
comparison = average.merge(
    serial,
    on="Image"
)

# Calculate speedup
comparison["Speedup"] = (
    comparison["Serial_Time"] /
    comparison["Execution_Time"]
)

# Calculate efficiency
comparison["Efficiency"] = (
    comparison["Speedup"] /
    comparison["Workers"]
) * 100

# Save complete analysis
comparison.to_csv(
    "results/final_performance_analysis.csv",
    index=False
)

print("\n===== FINAL PERFORMANCE ANALYSIS =====")
print(comparison.round(4).to_string(index=False))


# GRAPH 1: Execution time comparison

for image in comparison["Image"].unique():

    data = comparison[
        comparison["Image"] == image
    ]

    labels = [
        f"{row.Method}\n{row.Workers} workers"
        for row in data.itertuples()
    ]

    plt.figure(figsize=(11, 5))

    plt.bar(
        labels,
        data["Execution_Time"]
    )

    plt.title(f"Execution Time Comparison - {image}")
    plt.xlabel("Processing Configuration")
    plt.ylabel("Execution Time (Seconds)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    filename = image.split("/")[-1].replace(".jpg", "")

    plt.savefig(
        f"results/execution_time_{filename}.png"
    )

    plt.close()


# GRAPH 2: Speedup comparison

for image in comparison["Image"].unique():

    data = comparison[
        (comparison["Image"] == image) &
        (comparison["Method"] != "Serial")
    ]

    labels = [
        f"{row.Method}\n{row.Workers} workers"
        for row in data.itertuples()
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        labels,
        data["Speedup"]
    )

    plt.axhline(
        y=1,
        linestyle="--",
        label="Serial baseline"
    )

    plt.title(f"Speedup Comparison - {image}")
    plt.xlabel("Parallel Configuration")
    plt.ylabel("Speedup")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()

    filename = image.split("/")[-1].replace(".jpg", "")

    plt.savefig(
        f"results/speedup_{filename}.png"
    )

    plt.close()


# GRAPH 3: Parallel efficiency

parallel = comparison[
    comparison["Method"] != "Serial"
]

plt.figure(figsize=(10, 5))

for method in ["Multithreading", "Multiprocessing"]:

    data = parallel[
        parallel["Method"] == method
    ]

    efficiency = (
        data.groupby("Workers")["Efficiency"]
        .mean()
    )

    plt.plot(
        efficiency.index,
        efficiency.values,
        marker="o",
        label=method
    )

plt.title("Average Parallel Efficiency")
plt.xlabel("Number of Workers")
plt.ylabel("Efficiency (%)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "results/parallel_efficiency.png"
)

plt.close()


# Display fastest measured configuration
print("\n===== FASTEST MEASURED CONFIGURATION =====")

for image in comparison["Image"].unique():

    data = comparison[
        comparison["Image"] == image
    ]

    fastest = data.loc[
        data["Execution_Time"].idxmin()
    ]

    print("\nImage:", image)
    print("Method:", fastest["Method"])
    print("Workers:", fastest["Workers"])
    print(
        "Execution time:",
        round(fastest["Execution_Time"], 6),
        "seconds"
    )

print("\nAll graphs and reports generated successfully!")