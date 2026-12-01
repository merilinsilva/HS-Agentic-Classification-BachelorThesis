# This file sets everything up for the runs: reference files
# It also embedds and indexes the nomenclature

# get settings from config file
source "$(dirname "$0")/00-config.sh"

# get requirements version
pip freeze > logs/requirements_frozen.txt

# prepare reference data
# the section and chapter notes (hs_notes_2022.xlsx) are extracted beforehand in
# data_preparation/extract_nomenclature_and_catalogue/extract_section-chapter_notes.ipynb
python3 -m data_preparation.helpers.build_index


# file self-tests
python3 -m tools.nomenclature # search, get_code, get_subheading, get_notes
python3 -m tools.schema  # lists tools
python3 -m harness.masking # masking rules
python3 -m harness.sap_loader # splits, labels, overlap check, invalid codes
python3 -m harness.serialize # A,B,C texts and leak check
python3 -m llm.prompts # prompt combinations and hashes
python3 -m llm.decision # Decision schema, one real call
python3 -m llm.client # one call per configured model, for qwen, only if its server runs

echo "- setup done -"