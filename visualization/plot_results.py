"""Plot experiment results and performance metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def plot_results(
    query_metrics: list[dict[str, Any]],
    analysis_metrics: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if query_metrics:
        query_df = pd.DataFrame(query_metrics)
        query_plot = output_dir / "query_runtimes.png"
        plt.figure(figsize=(10, 5))
        plt.bar(query_df["query"], query_df["duration_sec"], color="tab:blue")
        plt.title("Fuzzy Query Execution Time")
        plt.xlabel("Query")
        plt.ylabel("Duration (seconds)")
        plt.tight_layout()
        plt.savefig(query_plot)
        plt.close()
        print(f"Saved query runtime plot to {query_plot}")

        count_plot = output_dir / "query_result_counts.png"
        plt.figure(figsize=(10, 5))
        plt.bar(query_df["query"], query_df["tuples_returned"], color="tab:green")
        plt.title("Fuzzy Query Result Counts")
        plt.xlabel("Query")
        plt.ylabel("Returned tuples")
        plt.tight_layout()
        plt.savefig(count_plot)
        plt.close()
        print(f"Saved query result count plot to {count_plot}")

    if analysis_metrics:
        analysis_df = pd.DataFrame(analysis_metrics)
        analysis_plot = output_dir / "analysis_durations.png"
        plt.figure(figsize=(10, 5))
        plt.bar(analysis_df["relation"], analysis_df["duration_sec"], color="tab:orange")
        plt.title("Relation Analysis Duration")
        plt.xlabel("Relation")
        plt.ylabel("Duration (seconds)")
        plt.tight_layout()
        plt.savefig(analysis_plot)
        plt.close()
        print(f"Saved analysis duration plot to {analysis_plot}")

        if "declared_ffds" in analysis_df.columns:
            ffd_plot = output_dir / "analysis_ffd_counts.png"
            plt.figure(figsize=(10, 5))
            plt.bar(analysis_df["relation"], analysis_df["declared_ffds"], color="tab:red")
            plt.title("Declared Fuzzy Functional Dependencies per Relation")
            plt.xlabel("Relation")
            plt.ylabel("Declared FFDs")
            plt.tight_layout()
            plt.savefig(ffd_plot)
            plt.close()
            print(f"Saved FFD count plot to {ffd_plot}")
