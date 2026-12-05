
import json
import csv
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"
GROUND_TRUTH_PATH = BASE_DIR / "output" / "ground_truth.json"
OUTPUT_DIR = BASE_DIR / "output"

COLLECTION_NAME = "requirements_corpus"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K_VALUES = [5, 10, 20]
MAX_K = max(TOP_K_VALUES)

QUERY_BATCH_SIZE = 32


# ============================================================
# STEP 1: INITIALIZE MODEL AND VECTOR DATABASE
# ============================================================

print("Loading embedding model...")

model = SentenceTransformer(EMBEDDING_MODEL)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

total_records = collection.count()

if total_records == 0:
    raise ValueError("ChromaDB collection is empty.")

print("Database connected successfully.")
print("Total sentences:", total_records)


# ============================================================
# STEP 2: RETRIEVAL FUNCTION
# ============================================================

def retrieve_sentences(query, top_k=5):

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_results = []

    for index in range(len(results["ids"][0])):

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        retrieved_results.append({

            "unique_id": results["ids"][0][index],

            "document_id": metadata["document_id"],

            "sentence_id": metadata["sentence_id"],

            "source_file": metadata["source_file"],

            "sentence_text": results["documents"][0][index],

            "distance": distance,

            "similarity": 1 - distance

        })

    return retrieved_results


# ============================================================
# STEP 3: EVALUATION METRICS
# ============================================================

def calculate_metrics(retrieved_ids, relevant_ids, k):

    retrieved_at_k = retrieved_ids[:k]

    relevant_set = set(relevant_ids)

    # Binary relevance for each retrieved result
    relevance = [
        1 if sentence_id in relevant_set else 0
        for sentence_id in retrieved_at_k
    ]

    hits = sum(relevance)

    # Precision@K
    precision = hits / k

    # Recall@K
    recall = hits / len(relevant_set) if relevant_set else 0

    # F1@K
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, is_relevant in enumerate(relevance, start=1):

        if is_relevant:
            reciprocal_rank = 1 / rank
            break

    # Average Precision@K
    precision_sum = 0
    relevant_count = 0

    for rank, is_relevant in enumerate(relevance, start=1):

        if is_relevant:

            relevant_count += 1

            precision_at_rank = relevant_count / rank

            precision_sum += precision_at_rank

    denominator = min(len(relevant_set), k)

    average_precision = (
        precision_sum / denominator
        if denominator > 0
        else 0
    )

    # DCG@K
    dcg = 0

    for rank, is_relevant in enumerate(relevance, start=1):

        if is_relevant:
            dcg += 1 / (
                __import__("math").log2(rank + 1)
            )

    # Ideal DCG@K
    ideal_relevant_count = min(len(relevant_set), k)

    idcg = sum(
        1 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    # nDCG@K
    ndcg = dcg / idcg if idcg > 0 else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mrr": reciprocal_rank,
        "map": average_precision,
        "ndcg": ndcg
    }


# ============================================================
# STEP 4: LOAD GROUND TRUTH
# ============================================================

def load_ground_truth():

    with open(
        GROUND_TRUTH_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        ground_truth = json.load(file)

    return ground_truth


# ============================================================
# STEP 5: PREPARE RELEVANT SENTENCE IDS
# ============================================================

def get_relevant_sentence_ids(query):

    relevant_ids = set()

    for document in query["relevant_documents"]:

        document_id = document["document_id"]

        for sentence_id in document["sentence_ids"]:

            unique_id = f"{document_id}_{sentence_id}"

            relevant_ids.add(unique_id)

    return relevant_ids


# ============================================================
# STEP 6: EVALUATE ALL GROUND TRUTH QUERIES
# ============================================================

def evaluate_retrieval():

    print("\nLoading ground truth...")

    ground_truth = load_ground_truth()

    print("Total ground truth queries:", len(ground_truth))

    # Exclude queries without relevance labels
    valid_queries = [
        query for query in ground_truth
        if get_relevant_sentence_ids(query)
    ]

    skipped_queries = len(ground_truth) - len(valid_queries)

    print("Queries with relevance labels:", len(valid_queries))
    print("Queries skipped:", skipped_queries)

    query_texts = [
        query["query"]
        for query in valid_queries
    ]

    # Generate embeddings in batches
    all_embeddings = []

    print("\nGenerating query embeddings...")

    for start in range(0, len(query_texts), QUERY_BATCH_SIZE):

        batch = query_texts[
            start:start + QUERY_BATCH_SIZE
        ]

        embeddings = model.encode(
            batch,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        all_embeddings.extend(embeddings.tolist())

    print("Query embeddings generated.")

    # Retrieve all queries in batches
    all_retrieved_results = []

    print("\nRetrieving relevant sentences...")

    for start in range(0, len(valid_queries), QUERY_BATCH_SIZE):

        end = min(
            start + QUERY_BATCH_SIZE,
            len(valid_queries)
        )

        batch_embeddings = all_embeddings[start:end]

        results = collection.query(
            query_embeddings=batch_embeddings,
            n_results=min(MAX_K, total_records),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        for index in range(len(batch_embeddings)):

            retrieved = []

            for rank in range(len(results["ids"][index])):

                metadata = results["metadatas"][index][rank]

                retrieved.append({

                    "unique_id": results["ids"][index][rank],

                    "document_id": metadata["document_id"],

                    "sentence_id": metadata["sentence_id"],

                    "source_file": metadata["source_file"],

                    "sentence_text": results["documents"][index][rank],

                    "distance": results["distances"][index][rank]

                })

            all_retrieved_results.append(retrieved)

        print(
            f"Processed {end}/{len(valid_queries)} queries"
        )

    # Calculate metrics for every query
    evaluation_rows = []

    # Store aggregate metrics
    metric_names = [
        "precision",
        "recall",
        "f1",
        "mrr",
        "map",
        "ndcg"
    ]

    aggregate_metrics = {
        k: {
            metric: []
            for metric in metric_names
        }
        for k in TOP_K_VALUES
    }

    for query, retrieved in zip(
        valid_queries,
        all_retrieved_results
    ):

        query_id = query["query_id"]

        relevant_ids = get_relevant_sentence_ids(query)

        retrieved_ids = [
            result["unique_id"]
            for result in retrieved
        ]

        row = {
            "query_id": query_id,
            "query": query["query"],
            "relevant_sentences": len(relevant_ids)
        }

        for k in TOP_K_VALUES:

            metrics = calculate_metrics(
                retrieved_ids,
                relevant_ids,
                k
            )

            for metric, value in metrics.items():

                row[f"{metric}@{k}"] = value

                aggregate_metrics[k][metric].append(value)

        evaluation_rows.append(row)

    # Calculate macro averages
    summary = {}

    print("\n========================================")
    print("RETRIEVAL EVALUATION RESULTS")
    print("========================================")

    for k in TOP_K_VALUES:

        summary[f"top_{k}"] = {}

        print(f"\nTop-{k} Metrics:")

        for metric in metric_names:

            values = aggregate_metrics[k][metric]

            average = (
                sum(values) / len(values)
                if values
                else 0
            )

            summary[f"top_{k}"][metric] = average

            print(
                f"{metric.upper()}@{k}: {average:.4f}"
            )

    summary["total_queries"] = len(ground_truth)

    summary["evaluated_queries"] = len(valid_queries)

    summary["skipped_queries"] = skipped_queries

    # Save per-query evaluation results
    csv_path = OUTPUT_DIR / "retrieval_evaluation.csv"

    if evaluation_rows:

        fieldnames = list(evaluation_rows[0].keys())

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(evaluation_rows)

    # Save aggregate metrics
    summary_path = OUTPUT_DIR / "retrieval_metrics.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nEvaluation completed.")

    print("Per-query results:", csv_path)

    print("Aggregate metrics:", summary_path)


# ============================================================
# STEP 7: INTERACTIVE RETRIEVAL
# ============================================================

def interactive_retrieval():

    print("\n========================================")
    print("REQUIREMENTS RETRIEVAL SYSTEM")
    print("========================================")

    while True:

        query = input(
            "\nEnter your query (or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retrieve_sentences(
            query,
            top_k=MAX_K
        )

        print("\nRetrieved Results:\n")

        for rank, result in enumerate(results, start=1):

            print(f"Rank: {rank}")

            print(
                f"Document ID: {result['document_id']}"
            )

            print(
                f"Sentence ID: {result['sentence_id']}"
            )

            print(
                f"Source: {result['source_file']}"
            )

            print(
                f"Similarity: {result['similarity']:.4f}"
            )

            print(
                f"Sentence: {result['sentence_text']}"
            )

            print("-" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    evaluate_retrieval()

    # interactive_retrieval()
