
import pandas as pd
import matplotlib.pyplot as plt

network = pd.read_csv("network_round_metrics.csv")
agents = pd.read_csv("network_agent_metrics.csv")

# Overall network evolution
metrics = [
    ("density", "Network density"),
    ("modularity", "Community modularity"),
    ("average_clustering", "Average clustering"),
    ("incoming_interaction_gini", "Hub concentration")
]

for column, label in metrics:
    plt.figure(figsize=(9, 5))
    plt.plot(network["round"], network[column], marker="o")
    plt.xlabel("Round")
    plt.ylabel(label)
    plt.title(f"{label} over time")
    plt.xticks(network["round"])
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Track the most prominent agents by incoming attention.
top_agents = (
    agents.groupby("agent")["incoming_interactions"]
    .sum()
    .nlargest(5)
    .index
)

plt.figure(figsize=(10, 6))

for name in top_agents:
    subset = agents[agents["agent"] == name]
    plt.plot(
        subset["round"],
        subset["incoming_interactions"],
        marker="o",
        label=name
    )

plt.xlabel("Round")
plt.ylabel("Cumulative incoming interactions")
plt.title("Emerging information hubs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
plt.savefig("emerging_information_hubs.png")