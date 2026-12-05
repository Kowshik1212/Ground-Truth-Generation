import re
import glob
import json
import xml.etree.ElementTree as ET
from pathlib import Path

XML_DIR = Path(r"C:\Users\Lenovo pc\OneDrive\Desktop\Ground Truth Generation\dataset")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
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