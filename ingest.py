
import json
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

CORPUS_PATH = Path("output/corpus.json")
DB_PATH = Path("chroma_db")

COLLECTION_NAME = "requirements_corpus"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

BATCH_SIZE = 500


# ============================================================
# STEP 1: LOAD CORPUS
# ============================================================

print("Loading corpus...")

with open(CORPUS_PATH, "r", encoding="utf-8") as file:
    corpus = json.load(file)

print("Documents loaded:", len(corpus))


# ============================================================
# STEP 2: INITIALIZE EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded successfully.")


# ============================================================
# STEP 3: INITIALIZE CHROMADB
# ============================================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print("Collection ready:", COLLECTION_NAME)


# ============================================================
# STEP 4: PREPARE SENTENCES AND METADATA
# ============================================================

ids = []
texts = []
metadatas = []

for document in corpus:

    document_id = document["document_id"]
    source_file = document["source_file"]

    for sentence in document["sentences"]:

        sentence_id = sentence["sentence_id"]
        sentence_text = sentence["text"]

        # Generate globally unique sentence ID
        unique_id = f"{document_id}_{sentence_id}"

        ids.append(unique_id)

        texts.append(sentence_text)

        metadatas.append({
            "document_id": document_id,
            "sentence_id": sentence_id,
            "source_file": source_file
        })


print("\nTotal sentences:", len(texts))


# ============================================================
# STEP 5: GENERATE EMBEDDINGS AND STORE IN CHROMADB
# ============================================================

print("\nStarting embedding generation and database insertion...")

total_sentences = len(texts)

for start in range(0, total_sentences, BATCH_SIZE):

    end = min(start + BATCH_SIZE, total_sentences)

    batch_texts = texts[start:end]

    batch_ids = ids[start:end]

    batch_metadatas = metadatas[start:end]

    # Generate embeddings
    embeddings = model.encode(
        batch_texts,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Store in ChromaDB
    collection.upsert(
        ids=batch_ids,
        documents=batch_texts,
        embeddings=embeddings.tolist(),
        metadatas=batch_metadatas
    )

    print(
        f"Inserted {end}/{total_sentences} sentences"
    )


# ============================================================
# STEP 6: VERIFY DATABASE
# ============================================================

print("\nVerifying database...")

print("Total records stored:", collection.count())

print("\n===================================")
print("INGESTION COMPLETED SUCCESSFULLY")
print("===================================")

print("Database location:", DB_PATH)
print("Collection:", COLLECTION_NAME)
print("Total sentences:", collection.count())
