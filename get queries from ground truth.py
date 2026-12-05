import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_PATH = BASE_DIR / "output" / "ground_truth.json"

def load_ground_truth():

    with open(
        GROUND_TRUTH_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        ground_truth = json.load(file)

    return ground_truth

ground_truth = load_ground_truth()

questionObjList = []

for queryObj in ground_truth:
    queryObjNew = {}
    queryObjNew['query_id'] = queryObj['query_id']
    queryObjNew['query'] = queryObj['query']
    queryObjNew['source_document'] = queryObj['relevant_documents'][0]['document_id']
    questionObjList.append(queryObjNew)

final_json_path = BASE_DIR / "output" / "queries.json"

with open(
    final_json_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        questionObjList,
        file,
        indent=4,
        ensure_ascii=False
    )