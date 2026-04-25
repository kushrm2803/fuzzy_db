"""End-to-end execution flow for the fuzzy relational DB engine."""

from __future__ import annotations

from pathlib import Path
import shutil
import time

import pandas as pd
import yaml

from core.dependencies.ffd import FuzzyFunctionalDependencies
from core.fuzzification.fuzzifier import Fuzzifier
from core.indexing.similarity_index import SimilarityIndex
from core.keys.fuzzy_keys import FuzzyKeys
from core.normalization.normalization import Normalization
from core.query.executor import QueryExecutor
from core.storage.db_manager import DBManager
from core.storage.loader import DataLoader
from experiments.generate_dataset import generate_datasets
from visualization.plot_results import plot_results


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "database.db"
SCHEMA_PATH = BASE_DIR / "config" / "schema.yaml"
DOMAINS_PATH = BASE_DIR / "config" / "domains.yaml"
SIMILARITY_PATH = BASE_DIR / "config" / "similarity.yaml"
QUERIES_PATH = BASE_DIR / "config" / "queries.yaml"
OUTPUT_DIR = BASE_DIR / "outputs"


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def clear_previous_run() -> None:
    print("Cleaning previous run outputs...")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
        print(f"  - Deleted old outputs directory: {OUTPUT_DIR}")
    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"  - Deleted old SQLite database: {DB_PATH}")


def load_crisp_data(db_path: Path) -> dict[str, list[dict]]:
    db = DBManager(str(db_path))
    return {
        "R1": db.fetch_table("R1"),
        "R2": db.fetch_table("R2"),
    }


def ensure_raw_data() -> tuple[Path, Path]:
    return generate_datasets(RAW_DIR)


def initialize_database(r1_path: Path, r2_path: Path) -> None:
    loader = DataLoader()
    print("Loading raw CSV datasets into SQLite storage...")
    loader.load(str(r1_path), "R1", str(DB_PATH))
    loader.load(str(r2_path), "R2", str(DB_PATH))
    print(f"SQLite database created at {DB_PATH}")


def fuzzify_relations(fuzzifier: Fuzzifier, crisp_data: dict[str, list[dict]]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for relation_name, rows in crisp_data.items():
        df = pd.DataFrame(rows)
        fuzzy_rows = fuzzifier.fuzzify_dataframe(relation_name, df)
        result[relation_name] = fuzzy_rows
        print(f"Fuzzified {relation_name}: {len(fuzzy_rows)} tuples")
    return result


def run_query_pipeline(fuzzy_data: dict[str, list[dict]]) -> list[dict[str, object]]:
    executor = QueryExecutor(
        str(SCHEMA_PATH),
        str(SIMILARITY_PATH),
        str(QUERIES_PATH),
        enable_indexing=True,
        index_threshold=0.25,
    )
    metrics: list[dict[str, object]] = []

    for query in executor.queries:
        query_name = query.get("name")
        print(f"Executing query: {query_name}")
        start_time = time.perf_counter()
        results = executor.execute_query(query_name, fuzzy_data)
        elapsed = time.perf_counter() - start_time
        print(f"  -> {len(results)} tuples returned")

        out_file = OUTPUT_DIR / "query_results" / f"{query_name}.csv"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        write_table(out_file, results)
        print(f"  -> Saved results to {out_file}")

        metrics.append(
            {
                "query": query_name,
                "duration_sec": round(elapsed, 4),
                "tuples_returned": len(results),
                "indexing_enabled": executor.enable_indexing,
            }
        )

    return metrics


def run_analysis(fuzzy_data: dict[str, list[dict]]) -> list[dict[str, object]]:
    print("Running dependency, key, normalization, and indexing analysis...")
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = yaml.safe_load(f)

    domain_map: dict[str, dict[str, str]] = {}
    for relation_name, relation_def in schema.get("relations", {}).items():
        domain_map[relation_name] = {
            attr_name: attr_meta.get("domain")
            for attr_name, attr_meta in relation_def.get("attributes", {}).items()
            if attr_meta.get("domain") is not None
        }

    similarity_engine = QueryExecutor(
        str(SCHEMA_PATH),
        str(SIMILARITY_PATH),
        str(QUERIES_PATH),
    ).similarity_engine
    index = SimilarityIndex(similarity_engine, threshold=0.25)
    index.build(fuzzy_data, domain_map)

    ffd_engine = FuzzyFunctionalDependencies(similarity_engine)
    key_engine = FuzzyKeys(similarity_engine)
    normalizer = Normalization()

    analysis_metrics: list[dict[str, object]] = []

    for relation_name, relation_def in schema.get("relations", {}).items():
        print(f"Analyzing relation: {relation_name}")
        rows = fuzzy_data.get(relation_name, [])
        relation_start = time.perf_counter()

        print("  - Fuzzy functional dependencies:")
        ffd_results: list[dict[str, object]] = []
        for dependency in relation_def.get("declared_ffds", []):
            result = ffd_engine.evaluate(rows, dependency, domain_map[relation_name])
            ffd_results.append(result)
            print(f"    * {result['label']} -> satisfaction {result['satisfaction_degree']}")
            details = OUTPUT_DIR / "dependency_results" / f"{relation_name}_{dependency.get('label', 'ffd')}.txt"
            details.parent.mkdir(parents=True, exist_ok=True)
            with open(details, "w", encoding="utf-8") as out:
                out.write(str(result))

        print("  - Fuzzy key analysis:")
        key_result = key_engine.validate(
            rows,
            relation_def.get("candidate_keys", []),
            domain_map[relation_name],
            alpha=0.9,
        )
        print(f"    * overall key validity: {key_result['overall_validity_degree']}")
        with open(OUTPUT_DIR / "dependency_results" / f"{relation_name}_keys.txt", "w", encoding="utf-8") as out:
            out.write(str(key_result))

        print("  - Normalization summary:")
        norm_result = normalizer.normalize(relation_name, relation_def)
        print(f"    * is_normalized: {norm_result['is_normalized']}")
        with open(OUTPUT_DIR / "dependency_results" / f"{relation_name}_normalization.txt", "w", encoding="utf-8") as out:
            out.write(str(norm_result))

        relation_elapsed = round(time.perf_counter() - relation_start, 4)
        analysis_metrics.append(
            {
                "relation": relation_name,
                "duration_sec": relation_elapsed,
                "declared_ffds": len(relation_def.get("declared_ffds", [])),
                "candidate_keys": len(relation_def.get("candidate_keys", [])),
                "indexable_attributes": len(domain_map.get(relation_name, {})),
            }
        )

    index_info = [
        (relation_name, attr, len(index.query_candidates(relation_name, attr, label)))
        for relation_name in fuzzy_data
        for attr in domain_map.get(relation_name, {})
        for label in ["Low", "Medium", "High"]
    ]
    print("  - Index coverage preview:")
    for relation_name, attr, count in index_info:
        print(f"    * {relation_name}.{attr} -> {count} indexed positions")

    return analysis_metrics


def write_performance_log(
    performance_dir: Path,
    query_metrics: list[dict[str, object]],
    analysis_metrics: list[dict[str, object]],
) -> None:
    performance_dir.mkdir(parents=True, exist_ok=True)
    summary_path = performance_dir / "performance_summary.txt"
    csv_path = performance_dir / "performance_summary.csv"

    with open(summary_path, "w", encoding="utf-8") as out:
        out.write("Query performance metrics:\n")
        for metric in query_metrics:
            out.write(f"{metric}\n")
        out.write("\nAnalysis performance metrics:\n")
        for metric in analysis_metrics:
            out.write(f"{metric}\n")

    if query_metrics:
        write_table(csv_path, query_metrics)

    print(f"Saved performance logs to {summary_path}")
    if csv_path.exists():
        print(f"Saved performance summary CSV to {csv_path}")


def main() -> None:
    print("Starting fuzzy relational DB pipeline...")
    clear_previous_run()
    r1_path, r2_path = ensure_raw_data()
    initialize_database(r1_path, r2_path)
    crisp_data = load_crisp_data(DB_PATH)
    fuzzifier = Fuzzifier(str(SCHEMA_PATH), str(DOMAINS_PATH))
    fuzzy_data = fuzzify_relations(fuzzifier, crisp_data)
    query_metrics = run_query_pipeline(fuzzy_data)
    analysis_metrics = run_analysis(fuzzy_data)

    perf_dir = OUTPUT_DIR / "performance"
    write_performance_log(perf_dir, query_metrics, analysis_metrics)

    plot_dir = OUTPUT_DIR / "plots"
    plot_results(query_metrics, analysis_metrics, plot_dir)

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
