"""Visualize saved election interaction networks and their communities.

This keeps the aggregation, layout, sizing, labeling, and edge styling used by
``election_gossip_info_seek.visualize_network`` while adding community colors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx


DEFAULT_INPUTS = (
    "emotion_election_interaction_network.graphml",
    "normal_election_interaction_network.graphml",
)


def load_network_graph(filename: Path) -> nx.MultiDiGraph:
    """Load a saved GraphML interaction network."""
    graph = nx.read_graphml(filename, force_multigraph=True)
    print(
        f"Loaded {filename}: {graph.number_of_nodes()} agents, "
        f"{graph.number_of_edges()} interaction records"
    )
    return graph


def aggregate_network(graph: nx.MultiDiGraph) -> nx.DiGraph:
    """Combine repeated interactions between each ordered pair."""
    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes())
    for source, target in graph.edges():
        if simple.has_edge(source, target):
            simple[source][target]["weight"] += 1
        else:
            simple.add_edge(source, target, weight=1)
    return simple


def to_undirected(graph: nx.DiGraph) -> nx.Graph:
    """Combine both directions of each relationship for community analysis."""
    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes())
    for source, target, data in graph.edges(data=True):
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += data["weight"]
        else:
            undirected.add_edge(source, target, weight=data["weight"])
    return undirected


def detect_communities(graph: nx.DiGraph) -> list[set[str]]:
    """Detect weighted communities using the election analysis algorithm."""
    undirected = to_undirected(graph)

    if not undirected.number_of_edges():
        return [{node} for node in undirected.nodes()]

    return [
        set(community)
        for community in nx.community.greedy_modularity_communities(
            undirected,
            weight="weight",
        )
    ]


def community_map(
    nodes: Iterable[str],
    communities: list[set[str]],
) -> dict[str, int]:
    """Return the community index for every node."""
    memberships = {
        node: index
        for index, community in enumerate(communities)
        for node in community
    }
    return {node: memberships.get(node, -1) for node in nodes}


def visualize_network(
    graph: nx.MultiDiGraph,
    filename: Path,
    title: str,
    label_top_n: int = 15,
    min_edge_weight: int = 1,
    layout_seed: int = 42,
) -> dict[str, float | int]:
    """Plot an aggregated directed network with one color per community."""
    simple = aggregate_network(graph)
    plot_graph = nx.DiGraph()
    plot_graph.add_nodes_from(simple.nodes())
    plot_graph.add_edges_from(
        (
            source,
            target,
            data,
        )
        for source, target, data in simple.edges(data=True)
        if data["weight"] >= min_edge_weight
    )

    communities = detect_communities(simple)
    memberships = community_map(plot_graph.nodes(), communities)
    if plot_graph.number_of_nodes() == 0:
        raise ValueError(f"{title} contains no nodes to plot")

    pos = nx.spring_layout(
        plot_graph,
        seed=layout_seed,
        k=2.0 / max(1, plot_graph.number_of_nodes()) ** 0.5,
        iterations=150,
        weight="weight",
    )

    activity = {
        node: plot_graph.in_degree(node, weight="weight")
        + plot_graph.out_degree(node, weight="weight")
        for node in plot_graph.nodes()
    }
    node_sizes = [250 + 35 * activity[node] for node in plot_graph.nodes()]
    ranked_nodes = sorted(activity, key=activity.get, reverse=True)
    labels = {
        node: str(node)
        for node in plot_graph.nodes()
        if node in set(ranked_nodes[: max(0, label_top_n)])
    }

    palette = plt.get_cmap("tab20")
    node_colors = [
        palette(memberships[node] % palette.N)
        for node in plot_graph.nodes()
    ]
    edges = list(plot_graph.edges(data=True))
    widths = [0.4 + 0.65 * data["weight"] ** 0.5 for _, _, data in edges]

    fig, ax = plt.subplots(figsize=(16, 12))
    nx.draw_networkx_nodes(
        plot_graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.9,
        linewidths=0.5,
        edgecolors="white",
    )
    nx.draw_networkx_edges(
        plot_graph,
        pos,
        ax=ax,
        edgelist=[(source, target) for source, target, _ in edges],
        width=widths,
        alpha=0.18,
        arrows=True,
        arrowsize=8,
        connectionstyle="arc3,rad=0.10",
        min_source_margin=5,
        min_target_margin=8,
    )
    nx.draw_networkx_labels(
        plot_graph,
        pos,
        labels=labels,
        ax=ax,
        font_size=8,
        font_weight="bold",
    )

    displayed_communities = sorted(set(memberships.values()))
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=f"Community {community + 1}",
            markerfacecolor=palette(community % palette.N),
            markersize=8,
        )
        for community in displayed_communities
        if community >= 0
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, title="Communities", loc="best")
    ax.set_title(
        f"{title}\n"
        f"{plot_graph.number_of_nodes()} agents | "
        f"{plot_graph.number_of_edges()} displayed directed ties | "
        f"{len(communities)} communities | labels: top {len(labels)} agents"
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    undirected = to_undirected(simple)
    modularity = (
        nx.community.modularity(
            undirected,
            communities,
            weight="weight",
        )
        if undirected.number_of_edges()
        else 0.0
    )
    summary = {
        "agents": simple.number_of_nodes(),
        "interaction_records": graph.number_of_edges(),
        "directed_ties": simple.number_of_edges(),
        "communities": len(communities),
        "modularity": modularity,
    }
    print(
        f"Saved {filename}: {summary['communities']} communities, "
        f"modularity={summary['modularity']:.3f}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Color-code communities in election GraphML networks."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[Path(filename) for filename in DEFAULT_INPUTS],
        help="GraphML files to visualize (default: the two saved test networks).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("network_visualizations"),
        help="Directory for generated PNG files.",
    )
    parser.add_argument("--label-top-n", type=int, default=15)
    parser.add_argument("--min-edge-weight", type=int, default=1)
    parser.add_argument("--layout-seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_path in args.inputs:
        graph = load_network_graph(input_path)
        output_path = args.output_dir / f"{input_path.stem}_communities.png"
        visualize_network(
            graph,
            output_path,
            title=input_path.stem.replace("_", " ").title(),
            label_top_n=args.label_top_n,
            min_edge_weight=args.min_edge_weight,
            layout_seed=args.layout_seed,
        )


if __name__ == "__main__":
    main()
