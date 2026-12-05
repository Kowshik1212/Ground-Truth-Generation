
import json
import os
from pathlib import Path
from collections import defaultdict

import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"
QUERIES_PATH = BASE_DIR / "output" / "queries.json"
OUTPUT_PATH = BASE_DIR / "output" / "ground_truth.json"

COLLECTION_NAME = "requirements_corpus"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

OPENAI_MODEL = "gpt-4o-mini"

TOP_K = 100


# --------------------------------------------------
# INITIALIZE CLIENTS
# --------------------------------------------------

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

total_records = collection.count()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# OPENAI STRUCTURED OUTPUT SCHEMA
# --------------------------------------------------

VALIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant_sentence_ids": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },
    "required": ["relevant_sentence_ids"],
    "additionalProperties": False
}


# --------------------------------------------------
# LOAD QUERIES
# --------------------------------------------------

def load_queries():

    with open(QUERIES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# RETRIEVE CANDIDATE SENTENCES FROM CHROMADB
# --------------------------------------------------

def retrieve_candidates(query):

    query_embedding = embedding_model.encode([query])

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(TOP_K, total_records),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    candidates = []

    for i in range(len(results["ids"][0])):

        candidates.append({
            "unique_id": results["ids"][0][i],
            "document_id": results["metadatas"][0][i]["document_id"],
            "sentence_id": results["metadatas"][0][i]["sentence_id"],
            "sentence_text": results["documents"][0][i]
        })

    return candidates


# --------------------------------------------------
# VALIDATE CANDIDATES USING OPENAI
# --------------------------------------------------

def validate_candidates(query, candidates):

    if not candidates:
        return []

    candidate_data = [
        {
            "unique_id": item["unique_id"],
            "document_id": item["document_id"],
            "sentence_id": item["sentence_id"],
            "sentence_text": item["sentence_text"]
        }
        for item in candidates
    ]

    prompt = f"""
You are evaluating sentence-level relevance for a
software requirements research dataset.

USER QUERY:
{query}

CANDIDATE SENTENCES:
{json.dumps(candidate_data, ensure_ascii=False)}

TASK:

Identify every candidate sentence that genuinely
provides information relevant to answering the query.

Rules:

1. Evaluate each sentence independently.
2. A sentence is relevant if it directly contributes
   useful information towards answering the query.
3. Include relevant sentences from ANY document.
4. Do not restrict relevance to the original source document.
5. Do not select sentences merely because they share keywords.
6. Do not infer information that is not present in the sentence.
7. Do not invent or modify sentence IDs.
8. A sentence can be relevant even if it provides only
   part of the answer.
9. If no candidate is relevant, return an empty array.

Return only the unique_id values of relevant sentences.
"""

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "relevance_validation",
                "strict": True,
                "schema": VALIDATION_SCHEMA
            }
        }
    )

    if response.status != "completed":
        raise RuntimeError(
            f"OpenAI response was not completed: {response.status}"
        )

    validation_result = json.loads(response.output_text)

    return validation_result["relevant_sentence_ids"]


# --------------------------------------------------
# BUILD FINAL GROUND TRUTH ENTRY
# --------------------------------------------------

def build_ground_truth_entry(query_item, candidates, relevant_ids):

    relevant_id_set = set(relevant_ids)

    # Only accept IDs that actually came from ChromaDB.
    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate["unique_id"] in relevant_id_set
    ]

    # Group relevant sentences by document.
    documents = defaultdict(list)

    for candidate in valid_candidates:

        documents[candidate["document_id"]].append({
            "sentence_id": candidate["sentence_id"],
            "sentence_text": candidate["sentence_text"]
        })

    relevant_documents = []

    for document_id, sentences in documents.items():

        relevant_documents.append({
            "document_id": document_id,

            "sentence_ids": [
                sentence["sentence_id"]
                for sentence in sentences
            ],

            "relevant_sentences": sentences
        })

    return {
        "query_id": query_item["query_id"],
        "query": query_item["query"],
        "relevant_documents": relevant_documents
    }


# --------------------------------------------------
# SAVE JSON
# --------------------------------------------------

def save_ground_truth(ground_truth):

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            ground_truth,
            file,
            indent=4,
            ensure_ascii=False
        )


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def generate_ground_truth():

    queries = load_queries()

    ground_truth = []

    print("Total queries:", len(queries))
    print("Total sentences in ChromaDB:", total_records)

    for index, query_item in enumerate(queries, start=1):

        query_id = query_item["query_id"]
        query = query_item["query"]

        print(f"\nProcessing {index}/{len(queries)}: {query_id}")

        # Step 1: Retrieve candidate sentences.
        candidates = retrieve_candidates(query)

        print("Retrieved candidates:", len(candidates))

        # Step 2: Validate candidates using OpenAI.
        relevant_ids = validate_candidates(
            query,
            candidates
        )

        print("Relevant candidates:", len(relevant_ids))

        # Step 3: Construct final ground truth entry.
        entry = build_ground_truth_entry(
            query_item,
            candidates,
            relevant_ids
        )

        ground_truth.append(entry)

        print(
            "Relevant documents:",
            len(entry["relevant_documents"])
        )

        # Save after every query to avoid losing progress.
        save_ground_truth(ground_truth)

    print("\nGround truth generation completed!")
    print("Saved to:", OUTPUT_PATH)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    generate_ground_truth()
