import os
import re
import glob
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file")

client = OpenAI(api_key=API_KEY)

MODEL = "gpt-4o-mini"

# Change this to the location of your XMLZIPFile directory
XML_DIR = Path(r"C:\Users\Lenovo pc\OneDrive\Desktop\Ground Truth Generation\dataset")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

queries_per_doc = 10

MAX_OUTPUT_TOKENS = 16000


# ============================================================
# STEP 1: LOAD XML FILES AND GENERATE OUR OWN IDs
# ============================================================

def split_into_sentences(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    # Basic sentence segmentation
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def load_documents():

    xml_files = sorted(
        file
        for file in glob.glob(
            str(XML_DIR / "**" / "*.xml"),
            recursive=True
        )
        if "__MACOSX" not in Path(file).parts
    )

    if not xml_files:
        raise FileNotFoundError(
            f"No XML files found in {XML_DIR}"
        )

    print(f"Found {len(xml_files)} XML files")

    documents = {}

    for index, file_path in enumerate(xml_files, start=1):

        document_id = f"DOC{index:03d}"

        try:
            tree = ET.parse(file_path)
            root = tree.getroot()

            # Extract all textual content from the XML
            full_text = " ".join(root.itertext())

            sentences = split_into_sentences(full_text)

            sentence_dictionary = {}

            for sentence_index, sentence in enumerate(
                sentences, start=1
            ):
                sentence_id = f"S{sentence_index:04d}"

                sentence_dictionary[sentence_id] = sentence

            documents[document_id] = {
                "source_file": Path(file_path).name,
                "sentences": sentence_dictionary
            }

            print(
                f"{document_id}: "
                f"{Path(file_path).name} | "
                f"{len(sentence_dictionary)} sentences"
            )

        except Exception as error:
            raise RuntimeError(
                f"Error processing {file_path}: {error}"
            )

    return documents


documents = load_documents()

print("\nTotal documents:", len(documents))


# ============================================================
# STEP 2: PREPARE CORPUS FOR LLM
# ============================================================

def prepare_corpus(documents):

    corpus = []

    for document_id, document in documents.items():

        corpus.append({
            "document_id": document_id,
            "source_file": document["source_file"],
            "sentences": [
                {
                    "sentence_id": sentence_id,
                    "text": sentence_text
                }
                for sentence_id, sentence_text
                in document["sentences"].items()
            ]
        })

    return corpus


corpus = prepare_corpus(documents)
documents_count = len(corpus)

corpus_path = OUTPUT_DIR / "corpus.json"

with open(
    corpus_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        corpus,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nCorpus successfully saved!")
print("Total documents:", documents_count)
print("Corpus location:", corpus_path)

# ============================================================
# HELPER: STRUCTURED OUTPUT API CALL
# ============================================================

def call_llm(prompt, schema_name, schema):

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        text={
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema
            }
        }
    )

    if response.status != "completed":

        raise RuntimeError(
            f"API response was not completed. "
            f"Status: {response.status}. "
            f"Details: {response.incomplete_details}"
        )

    if not response.output_text:
        raise RuntimeError("The API returned empty output")

    return json.loads(response.output_text)


# ============================================================
# STEP 3: STAGE 1 - GENERATE 100 QUERIES AND INITIAL LABELS
# ============================================================

stage1_schema = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "query_id": {
                        "type": "string"
                    },
                    "query": {
                        "type": "string"
                    },
                    "initial_relevance": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "document_id": {
                                    "type": "string"
                                },
                                "sentence_ids": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                }
                            },
                            "required": [
                                "document_id",
                                "sentence_ids"
                            ],
                            "additionalProperties": False
                        }
                    }
                },
                "required": [
                    "query_id",
                    "query",
                    "initial_relevance"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["queries"],
    "additionalProperties": False
}

def stage1_prompt_func(doc_number,queries):
    stage1_prompt = f"""
    You are an expert in Software Requirements Engineering.

    Your task is to create a ground-truth retrieval dataset
    from the provided software requirements corpus.

    CORPUS:
    {json.dumps(corpus[doc_number], ensure_ascii=False)}

    TASK:

    Generate exactly {queries} diverse natural-language
    questions that can be answered using this corpus.

    Requirements:

    1. Questions must be realistic questions that a software
    engineer, analyst, or requirements engineer might ask.

    2. Questions must be answerable using the provided corpus.

    3. Questions should cover different requirements, constraints,
    functionalities, behaviors, interfaces, and other relevant
    information present in the documents.

    4. Avoid duplicate or nearly identical questions.

    5. For every question, identify all relevant documents and
    relevant sentences in those documents.

    6. Use ONLY the document IDs and sentence IDs provided in
    the corpus. Do not create new IDs.

    7. A question may have relevant sentences from multiple
    documents.

    8. A document may contain multiple relevant sentences for
    the same question.

    9. Do not include sentences that are only loosely related.

    10. Assign query IDs sequentially: Q001, Q002, ... Q100.

    OUTPUT:
    Return the questions and their initial relevance labels
    using the required JSON schema.
    """

    return stage1_prompt

print("\nStarting Stage 1: Query generation...")

queries = []

for doc_number in range(documents_count):

    print(f"Generating queries for DOC{doc_number + 1:03d}")

    stage1_prompt = stage1_prompt_func(
        doc_number,
        queries_per_doc
    )

    stage1_result = call_llm(
        stage1_prompt,
        "stage1_query_generation",
        stage1_schema
    )

    # Extend instead of append
    queries.extend(stage1_result["queries"])


# Assign globally unique query IDs
for index, query in enumerate(queries, start=1):
    query["query_id"] = f"Q{index:03d}"


print("Stage 1 completed successfully.")
print("Generated queries:", len(queries))



# ============================================================
# STEP 4: VALIDATE IDs AND RETRIEVE EXACT SENTENCE TEXT
# ============================================================

ground_truth = []
csv_rows = []

invalid_ids = []

for result in queries:

    query_id = result["query_id"]
    original_query = result["query"]

    relevant_documents = []

    for item in result["initial_relevance"]:

        document_id = item["document_id"]

        if document_id not in documents:
            invalid_ids.append(
                f"Invalid document ID: {document_id}"
            )
            continue

        valid_sentence_ids = []
        relevant_sentences = []

        for sentence_id in item["sentence_ids"]:

            sentence_dictionary = documents[
                document_id
            ]["sentences"]

            if sentence_id not in sentence_dictionary:
                invalid_ids.append(
                    f"Invalid sentence ID: "
                    f"{document_id}/{sentence_id}"
                )
                continue

            sentence_text = sentence_dictionary[sentence_id]

            valid_sentence_ids.append(sentence_id)

            relevant_sentences.append({
                "sentence_id": sentence_id,
                "sentence_text": sentence_text
            })

            csv_rows.append({
                "query_id": query_id,
                "query": original_query,
                "document_id": document_id,
                "source_file": documents[
                    document_id
                ]["source_file"],
                "sentence_id": sentence_id,
                "sentence_text": sentence_text
            })

        if valid_sentence_ids:

            relevant_documents.append({
                "document_id": document_id,
                "sentence_ids": valid_sentence_ids,
                "relevant_sentences": relevant_sentences
            })

    ground_truth.append({
        "query_id": query_id,
        "query": original_query,
        "relevant_documents": relevant_documents
    })


# ============================================================
# STEP 5: SAVE FINAL DATASET
# ============================================================

if invalid_ids:
    print("\nWARNING: Invalid IDs were returned:")
    for invalid_id in invalid_ids:
        print(invalid_id)

final_json_path = OUTPUT_DIR / "ground_truth.json"

with open(
    final_json_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        ground_truth,
        file,
        indent=4,
        ensure_ascii=False
    )


# CSV: one row per relevant query-sentence pair
csv_path = OUTPUT_DIR / "ground_truth.csv"

columns = [
    "query_id",
    "query",
    "document_id",
    "source_file",
    "sentence_id",
    "sentence_text"
]

df = pd.DataFrame(csv_rows, columns=columns)

df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)


# Save document and sentence ID mapping for reproducibility
mapping = {
    document_id: {
        "source_file": document["source_file"],
        "sentence_ids": list(
            document["sentences"].keys()
        )
    }
    for document_id, document in documents.items()
}

with open(
    OUTPUT_DIR / "document_id_mapping.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        mapping,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# STEP 7: SUMMARY
# ============================================================

total_relevant_sentences = sum(
    len(row["sentence_ids"])
    for query in ground_truth
    for row in query["relevant_documents"]
)

queries_without_labels = [
    query["query_id"]
    for query in ground_truth
    if not query["relevant_documents"]
]

print("\n===================================")
print("GROUND-TRUTH GENERATION COMPLETED")
print("===================================")

print("Documents:", len(documents))
print("Queries:", len(ground_truth))
print("Relevant sentence mappings:", total_relevant_sentences)
print("Queries without relevant sentences:", len(queries_without_labels))

print("\nOutput files:")
print("1.", OUTPUT_DIR / "stage1_initial_labels.json")
print("2.", OUTPUT_DIR / "ground_truth.json")
print("3.", OUTPUT_DIR / "ground_truth.csv")
print("4.", OUTPUT_DIR / "document_id_mapping.json")

if queries_without_labels:
    print("\nQueries requiring manual review:")
    print(queries_without_labels)
