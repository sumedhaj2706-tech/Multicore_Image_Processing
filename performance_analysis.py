import pandas as pd

# Read benchmark results
df = pd.read_csv("results/benchmark_results.csv")

# Calculate average execution time for each image
average = df.groupby("Image")[
    ["Serial", "Multithreading", "Multiprocessing"]
].mean().reset_index()

# Calculate speedup
average["Thread_Speedup"] = (
    average["Serial"] / average["Multithreading"]
)

average["Process_Speedup"] = (
    average["Serial"] / average["Multiprocessing"]
)

# Calculate efficiency (4 workers)
average["Thread_Efficiency"] = (
    average["Thread_Speedup"] / 4
) * 100

average["Process_Efficiency"] = (
    average["Process_Speedup"] / 4
) * 100

# Display results
print("\n===== PERFORMANCE ANALYSIS =====")

print(average.round(4).to_string(index=False))

# Save analysis
average.to_csv(
    "results/performance_analysis.csv",
    index=False
)

print("\nPerformance analysis saved successfully!")