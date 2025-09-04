from langchain_community.document_loaders import PyPDFLoader
from DCFModel import DCFModel
from dcf import dcf
from tgr import tgr
from pathlib import Path   
import json

# loader = PyPDFLoader("Downloads/walmart-filing.pdf")
# docs = loader.load()
# print(f"Extracted {len(docs)} pages")
# print(docs[0].page_content if docs else "No content")

# l = dcf("TGT", 0.0419)
# l.calculateMarginOfSafety()
# model = tgr("NUE")
# tax_rate_set = model.find_tax_rate()
# tax_rate_averaged= sum(tax_rate_set.values()) / len(tax_rate_set)
# tgr = model.calculate_tgr()
# l = dcf("NUE", tgr, tax_rate_averaged)
# l.calculateMarginOfSafety()
json_directory = Path("./cohere_datasets")   

for json_file in json_directory.iterdir():
    if json_file.suffix == ".json":  # only process .json files
        with open(json_file, "r") as f:
            data = json.load(f)  # load the JSON

        # If the JSON is a list of objects
        output_file = json_file.with_suffix(".jsonl")
        with open(output_file, "w") as out_f:
            for record in data:
                out_f.write(json.dumps(record) + "\n")

        print(f"Converted {json_file} → {output_file}")