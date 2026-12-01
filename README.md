# LLM-Based HS Tariff Classification of Industrial Materials

This repository contains the code for a bachelor's thesis at the University of Zurich. The thesis studies how large language models can assign six-digit Harmonized System (HS 2022) codes to industrial materials taken from an SAP system. It compares a fixed retrieval pipeline with a tool-using agent and with a full-context model that receives the complete nomenclature in its prompt. Every LLM system is measured against non-LLM baselines on an expert-annotated gold set.

The experiments address the following research questions.

| ID | Question |
|----|----------|
| RQ1 | Does the an increase in product information improve the agent's performance? |
| RQ2 | Does an autonomous iteration budget (autonomous agent) perform better compared to a single-pass iteration (agentic workflow)? |
| RQ3 | Does an agent perform better HS-classification compared to a classical statistical model? |
| Ablations | Effect of a recommended workflow, restricted web search, classification tips and kNN precedents on the agent |
| Silver | To what extent do the systems reproduce the codes currently stored in SAP? |

## Input conditions

Each material is serialized into text in one of three conditions before it reaches a model.

| Condition | Content |
|-----------|---------|
| A | Material description only |
| B | Condition A plus product hierarchy and characteristics |
| C | Condition B plus the bill of materials (BOM) |

Tariff codes and plant codes are masked in every condition together with internal identifiers so that a model cannot copy the label from its input.

## Repository structure

```
BachelorThesis_Code/
├── main/                 Shell scripts that run the experiments in order (00 to 08)
├── data_preparation/     Extraction and splitting of SAP data and the HS nomenclature
├── harness/              Data loading and serialization that run before any model call
├── llm/                  Model client, prompt templates, decision schema plus run logging
├── tools/                Tool implementations the agent can call
├── runners/              Experiment runners (baselines, pipeline, agent, full context)
├── evaluation/           Metrics, significance tests, plots and error analysis
├── data/                 Raw and processed data (largely excluded from version control)
├── runs/                 Per-run JSONL logs written by the runners
├── results/              Evaluation output, one folder per research question
├── logs/                 Console logs of every shell script and the frozen package versions
└── requirements.txt      Pinned Python dependencies
└── .env.example          Contains all the environmental variables that are needed to reproduce the experiments
```

### `data_preparation/`

Scripts and notebooks that turn the company exports and the WCO documents into the datasets used by the runners.

| Path | Purpose |
|------|---------|
| `qliksense_scripts/*.qvs` | Qlik Sense load scripts that export tariff codes, material configurations, material status and BOM chains from the SAP data model |
| `helpers/combine_data.py` | Merges the exported tables into `data/processed_data/combined_data.xlsx` without changing row count or order |
| `helpers/csv_to_xlsx.py` | Converts CSV exports to Excel |
| `helpers/translate_excel.py` | Translates the expert and company condition columns from German to English with a cached LLM call |
| `helpers/build_index.py` | Builds the hybrid BM25 and embedding search index over the HS 2022 nomenclature |
| `helpers/test_tokenizer.py` | Compares tokenizers for the BM25 index on the dev split |
| `statistics_and_filtering/data_filtering.ipynb` | Filters the combined data to materials with valid HS codes |
| `statistics_and_filtering/combined_data_statistics.ipynb` | Descriptive statistics and missing rates of the filtered data |
| `statistics_and_filtering/calculate_BOM_statistics.py` | Reports per product family how far BOM chains are traced down to pulp |
| `statistics_and_filtering/cohens_kappa_goldset.ipynb` | Inter-annotator agreement (Cohen's kappa) on the gold set |
| `set_extractions/material_sampler.py` | Selects a maximally diverse gold sample through stratified seeding and greedy k-center sampling |
| `set_extractions/create_silver_set.ipynb` | Builds the silver set with the plant consensus code as label |
| `set_extractions/extract_dev_set.py` | Draws a stratified dev split of about 250 materials from the silver set |
| `extract_nomenclature_and_catalogue/extract_nomenclature.ipynb` | Parses the WCO HS 2022 chapter PDFs into a structured nomenclature table |
| `extract_nomenclature_and_catalogue/extract_section-chapter_notes.ipynb` | Extracts section and chapter notes into `hs_notes_2022.xlsx` |

### `harness/`

Deterministic code that prepares each material before a model sees it. The model never reads data files directly.

| File | Purpose |
|------|---------|
| `sap_loader.py` | Loads the data splits, normalizes codes to HS-6, derives labels and flags invalid codes |
| `masking.py` | Detects and masks tariff-code-like strings in material texts and logs every replacement |
| `serialize.py` | Produces the condition A, B or C text for a material and checks for label leakage |
| `build_fulltext.py` | Writes the hierarchical full-text nomenclature (about 180,000 tokens) used by the full-context runner |

### `llm/`

| File | Purpose |
|------|---------|
| `client.py` | Unified chat client for Azure-hosted models (`gpt`, `deepseek`, `kimi`) and a local Qwen model served by llama.cpp, with token cost tracking |
| `decision.py` | Pydantic schema of the final decision with the derived `submit_decision` tool schema and validation feedback for the model |
| `prompts.py` | Loads and fills the prompt templates and computes a hash over all prompts and tool schemas |
| `run_logger.py` | Writes the configuration file together with the step and decision logs of each run |
| `prompts/` | Markdown prompt templates. `prompts_explained.md` documents how they are combined |

### `tools/`

Functions exposed to the agent through native function calling. The JSON schemas live in `schema.py`.

| Tool | Implementation | Description |
|------|----------------|-------------|
| `search_nomenclature` | `nomenclature.py` | Hybrid lexical and semantic search over HS 2022 subheadings |
| `get_code` | `nomenclature.py` | Looks up a single code and its full path |
| `get_subheadings` | `nomenclature.py` | Lists the subheadings below a heading |
| `get_notes` | `nomenclature.py` | Returns section and chapter notes |
| `web_search` | `web.py` | Search restricted to an allowlist of domains, with cached and masked results (ablation only) |
| `similar_materials` | `precedents.py` | kNN precedents from the SAP history with grouped exclusion (ablation only) |

`embeddings.py` and `text.py` hold the shared embedding model and BM25 tokenizer so that the index and the queries are always processed identically.

### `runners/`

| Runner | Description |
|--------|-------------|
| `knn.py` | Non-LLM baselines. The majority class baseline predicts the most frequent code. The kNN variants retrieve neighbours from the SAP history or from the nomenclature text |
| `pipeline.py` | Fixed sequence of query rewriting, one retrieval call, one decision call and a validity check |
| `agent.py` | Tool-using agent loop with a step budget and a CRITIC-style verification before the final decision |
| `fullcontext.py` | Single call with the entire nomenclature and its notes in the system prompt |

All runners share the command-line arguments `--split {dev,test,gold}`, `--condition {A,B,C}` and `--n` for a quick subset. The LLM runners accept `--model` and `--workers`. The agent takes additional flags (`--max-steps`, `--workflow`, `--web`, `--tips`, `--knn`) that switch individual ablations on.

### `evaluation/`

| File | Purpose |
|------|---------|
| `data.py` | Collects all logged runs into one table with one row per run and material |
| `metrics.py` | Accuracy at chapter, heading and HS-6 level, bootstrap confidence intervals, McNemar tests with Holm correction, calibration (ECE, Brier score), risk-coverage, cost and latency |
| `errors.py` | Automatic error categories, tool-use flags, retrieval recall@k and an Excel sheet for manual error coding |
| `plots.py` | Reliability diagrams and risk-coverage curves |
| `evaluate.py` | Entry point that writes all tables and figures to `results/<name>` |
| `manual_table_evaluation.ipynb` | Additional tables and figures for the thesis, stored in `evaluation/figures/` |

## Requirements

- macOS or Linux with `bash`
- Python 3.12 (the scripts call `python3.12` to create the virtual environment)
- Access to Azure OpenAI deployments for the hosted models and the embedding model
- Optional: a Brave Search API key for the web search ablation
- Optional: a running [llama.cpp](https://github.com/ggml-org/llama.cpp) server with Qwen3.5-35B-A3B for the local model comparison

## Files with paths

The repository contains no absolute paths to a local machine. Every script works out the repository root itself, so the repository can be cloned to any folder and under any folder name.

| Where | How the root is determined |
|-------|----------------------------|
| Python modules (`harness/`, `llm/`, `tools/`, `runners/`, `evaluation/`) | `Path(__file__).resolve().parents[1]` |
| Python scripts in `data_preparation/<subfolder>/` | `Path(__file__).resolve().parents[2]` |
| Jupyter notebooks | `ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "requirements.txt").exists())`, i.e. the first parent folder of the notebook's working directory that contains `requirements.txt` |
| Shell scripts in `main/` | `ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"` in `00-config.sh` |

All data paths are then built relative to this root, for example `ROOT / "data/nomenclature_2022/hs_nomenclature_2022.xlsx"`. Notebooks must therefore be opened from inside the repository so that `requirements.txt` can be found.

### Paths that must be replaced manually

Only the following locations point to systems outside the repository and must be adapted to your environment.

| File | Location | What to replace |
|------|----------|-----------------|
| `data_preparation/qliksense_scripts/*.qvs` | every `FROM [lib://QlikView_Prod...]` and `SET QVDPath = "lib://QlikView_Prod_QVDs/"` | Qlik Sense data connections to the SAP QVD files. Replace them with the names of your own Qlik data connections |
| `data_preparation/qliksense_scripts/mdm_material_configurations.qvs` | line 152, `LET vOut = ...` | Output folder of the exported CSV files |
| `data_preparation/qliksense_scripts/bill_of_material_chains.qvs` | lines 121 and 403, `LET vOut = ...` | Output folder of the exported CSV files |
| `data_preparation/qliksense_scripts/material_status.qvs` | line 14, `STORE ... INTO [lib://W-Transfer ...]` | Output path of `Material_Status.csv` |
| `data_preparation/qliksense_scripts/paper_board_configurations.qvs` | line 135, `STORE ... INTO [lib://W-Transfer ...]` | Output path of `Material_Configs.csv` |
| `.env` | `QWEN_LOCAL_URL` | URL of your local llama.cpp server (see below) |

After the export, copy the files from the Qlik output folder into `data/raw_data/` and convert them to `.xlsx` where the table below requires it (`helpers/csv_to_xlsx.py` does this).

### Expected file locations

The scripts read and write the following files relative to the repository root. Files you produce outside the scripts (Qlik exports, expert annotations, WCO PDFs) must be placed under exactly these names.

| Path | Produced by | Read by |
|------|-------------|---------|
| `data/raw_data/tarif_codes_materials.xlsx`, `Material_Configs.xlsx`, `BOM_Chains.xlsx`, `Material_Status.xlsx` | Qlik export | `helpers/combine_data.py`, `calculate_BOM_statistics.py` |
| `data/raw_data/Material_Weights.csv`, `Material_UoM.csv`, `ZZVC_E1_FORMAT.csv` (optional) | Qlik export | `helpers/combine_data.py` |
| `data/processed_data/combined_data.xlsx` | `helpers/combine_data.py` | `data_filtering.ipynb` |
| `data/filtered_data/combined_data_hs_codes_with_attributes.xlsx` | `data_filtering.ipynb` | `combined_data_statistics.ipynb`, `set_extractions/material_sampler.py` |
| `data/filtered_data/combined_data_hs_codes_final.xlsx` | `combined_data_statistics.ipynb` | `create_silver_set.ipynb` |
| `data/filtered_data/hs_review_sample_300_active.xlsx` | `material_sampler.py` (writes `..._active_test.xlsx`, rename after review) | `create_silver_set.ipynb` |
| `data/filtered_data/hs_review_sample_300_evaluated_en.xlsx` | expert annotation, then `helpers/translate_excel.py` | `cohens_kappa_goldset.ipynb` |
| `data/weidmann_SAP_final_data/gold_set.xlsx` | expert annotation | `harness/sap_loader.py` |
| `data/weidmann_SAP_final_data/sap_silver_set.xlsx` | `create_silver_set.ipynb` | `set_extractions/extract_dev_set.py` |
| `data/weidmann_SAP_final_data/dev/sap_silver_dev.xlsx`, `test/sap_silver_test.xlsx` | `extract_dev_set.py` (writes both to `data/weidmann_SAP_final_data/`, move them into `dev/` and `test/`) | `harness/sap_loader.py` |
| `data/all_WCO_HS_chapters/*.pdf` | download from the WCO | both nomenclature notebooks |
| `data/nomenclature_2022/hs_nomenclature_2022.xlsx` | `extract_nomenclature.ipynb` (writes to `data/`, move it into `data/nomenclature_2022/`) | `harness/`, `tools/`, `helpers/build_index.py` |
| `data/nomenclature_2022/hs_notes_2022.xlsx` | `extract_section-chapter_notes.ipynb` | `tools/nomenclature.py`, `harness/build_fulltext.py` |
| `data/nomenclature_2022/nomenclature_index.pkl` and `_meta.json` | `helpers/build_index.py` | `tools/nomenclature.py`, `llm/run_logger.py` |
| `data/gir/GIR.md` | provided | `llm/prompts.py`, `runners/fullcontext.py` |
| `data/cache/web/`, `data/cache/knn/` | created automatically | `tools/web.py`, `tools/precedents.py` |
| `.env` | copy of `.env.example` | `llm/client.py` |


### Environment variables

Create a `.env` file in the repository root with the following keys. The file is read by `python-dotenv` and must never be committed.

```
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=
EMB_DEPLOYMENT=
EMB_MODEL_VERSION=
GPT_DEPLOYMENT=
GPT_MODEL_VERSION=
DEEPSEEK_DEPLOYMENT=
DEEPSEEK_MODEL_VERSION=
KIMI_DEPLOYMENT=
KIMI_MODEL_VERSION=
BRAVE_API_KEY=
QWEN_LOCAL_URL=
```

## Data preparation

The SAP data is confidential and is not part of this repository. The folders `data/raw_data/`, `data/processed_data/`, `data/filtered_data/` and `data/weidmann_SAP_final_data/` are listed in `.gitignore`. Reproducing the experiments requires the following steps to be carried out once.

1. **Export from SAP.** Run the Qlik Sense scripts in `data_preparation/qliksense_scripts/` and place the resulting files in `data/raw_data/`.
2. **Combine.** Run `python3 -m data_preparation.helpers.combine_data` to create `data/processed_data/combined_data.xlsx`.
3. **Filter and describe.** Execute `data_filtering.ipynb` followed by `combined_data_statistics.ipynb` in `data_preparation/statistics_and_filtering/`. The BOM coverage report is produced by `calculate_BOM_statistics.py` and stored in `data/statistics/`.
4. **Gold set.** Draw the expert review sample with `set_extractions/material_sampler.py`. After the expert annotation, translate the condition columns with `helpers/translate_excel.py` and compute the inter-annotator agreement in `cohens_kappa_goldset.ipynb`. The final file is `data/weidmann_SAP_final_data/gold_set.xlsx`.
5. **Silver set and splits.** Run `create_silver_set.ipynb` to create `sap_silver_set.xlsx`, then `set_extractions/extract_dev_set.py` to separate the dev split. The remaining silver materials form the test split in `data/weidmann_SAP_final_data/test/`.
6. **Nomenclature.** Download the WCO HS 2022 chapter PDFs into `data/all_WCO_HS_chapters/`. Run `extract_nomenclature.ipynb` and `extract_section-chapter_notes.ipynb` to obtain `hs_nomenclature_2022.xlsx` and `hs_notes_2022.xlsx` in `data/nomenclature_2022/`. The General Rules of Interpretation used in the prompts are stored in `data/gir/GIR.md`.

## Running the experiments

All experiments are driven by the numbered shell scripts in `main/`. Each script sources `00-config.sh`, changes into the repository root, activates the virtual environment and writes a timestamped log to `logs/`. Scripts are executed from the repository root.

```bash
bash main/01-setup.sh
```

### Shared configuration: `00-config.sh`

This file holds every setting that is shared across the experiments. Edit values here and nowhere else.

| Variable | Default | Meaning |
|----------|---------|---------|
| `MAIN_MODEL` | `gpt` | Model used for the runner comparison and the ablations |
| `AGENT_MODELS` | `gpt deepseek kimi qwen` | Models compared inside the agent |
| `BEST_CONDITION` | `B` | Input condition fixed after the dev decisions |
| `MAX_STEPS` | `10` | Step budget of the agent |
| `MAIN_WORKFLOW` | empty | Workflow recommendation in the main agent prompt (empty means off) |
| `ABLATION_WORKFLOW` | `--workflow` | Workflow setting tested in the ablation |
| `REPS` | `3` | Repetitions per LLM system on the gold set |
| `SILVER_N` | `500` | Size of the stratified silver sample |
| `WORKERS` | `3` | Materials processed in parallel per run |

On its first execution the script creates the virtual environment `hs_class_venv` and installs `requirements.txt`. Packages are reinstalled only when the hash of `requirements.txt` changes.

### Execution order

| Script | Split | Description |
|--------|-------|-------------|
| `01-setup.sh` | | Freezes package versions, builds the nomenclature index and runs the self-tests of every module |
| `02-smoke_dev.sh` | dev | Runs every runner and every model on a handful of materials to verify the chain end to end. Results are not reported |
| `03-dev_decisions.sh` | dev | Runs pipeline and agent on 60 dev materials per condition, with and without workflow, plus a pipeline run without query rewriting. The outcome determines the condition and agent settings in `00-config.sh` |
| `04-gold_baseline.sh` | gold | Majority class baseline plus the kNN baselines over SAP history and nomenclature text |
| `05-gold_runners.sh` | gold | Pipeline and agent for conditions A to C, the full-context model on the best condition, repeated `REPS` times |
| `05b-gold-runners-rep3-BC.sh` | gold | Recovery script that repeats the third repetition for conditions B and C |
| `06-gold_models.sh` | gold | Agent with `deepseek` and `kimi` on the best condition (the `gpt` runs from step 05 are reused) |
| `06b-gold_gwen.sh` | gold | Agent with the local Qwen model. Aborts early when the llama.cpp server is unreachable |
| `07-gold-ablations.sh` | gold | Agent ablations with workflow recommendation, web search, classification tips and kNN precedents |
| `07b-silver-runs.sh` | test | Baselines and LLM runners on a stratified silver sample to measure the reproduction rate of SAP codes |
| `08-evaluate.sh` | gold, test | Evaluates all logged runs and writes one results folder per research question |

After `03-dev_decisions.sh`, inspect `results/dev_decisions/` and adjust `BEST_CONDITION` and the agent settings (`MAX_STEPS`, `MAIN_WORKFLOW`) in `00-config.sh` before any gold run is started. Fixing these values on the dev split keeps the gold set free from tuning.

The local Qwen model requires a llama.cpp server in a separate terminal before `06b-gold_gwen.sh` is started, for example:

```bash
llama-server -hf unsloth/Qwen3.5-35B-A3B-GGUF:UD-Q4_K_XL --port 8080
```

`QWEN_LOCAL_URL` in `.env` must point to the OpenAI-compatible endpoint of this server (for example `http://localhost:8080/v1`).

### Running a single configuration

Every runner can be called directly for debugging or for an individual configuration.

```bash
python3 -m runners.agent --split dev --condition B --model gpt --n 10 --max-steps 10 --tips
python3 -m runners.pipeline --split gold --condition A --model gpt --workers 3
python3 -m evaluation.evaluate --split gold --name my_comparison --compare "agent|gpt|B" "pipeline|gpt|B"
```

System names passed to `--compare` follow the pattern `mode|model|condition[|flag]`, for example `agent|gpt|B|web`.

## Outputs

**Run logs.** Each runner invocation creates `runs/<timestamp>_<mode>_<model>_<condition>/` with three log files. `config.json` records the configuration together with the prompt hash and index version. `steps.jsonl` contains one line per model call or tool call. `decisions.jsonl` contains the final decision per material. The run folders are not intended for publication since they contain material texts.

**Results.** `08-evaluate.sh` writes the following folders to `results/`.

| Folder | Content |
|--------|---------|
| `gold_all` | All gold systems together, including the qualitative error sheet |
| `rq1_information` | Conditions A to C for pipeline and agent |
| `rq2_runners` | Baselines compared with every LLM runner |
| `rq3_models` | Agent with different base models |
| `abl_workflow`, `abl_web`, `abl_tips`, `abl_knn` | Paired comparisons of each ablation against the main agent |
| `reproduce_sap` | Reproduction rate of SAP codes on the silver sample |

Typical files per folder are `accuracy.csv`, `significance.csv`, `calibration.csv`, `agent_steps.csv`, `retrieval_recall.csv`, `disagreement.csv`, `reliability.png` and `risk_coverage.png`.

## Reproducibility

- Model calls use temperature 0 where the provider supports it. Qwen uses the sampling settings recommended by its authors.
- Every run logs a hash over all prompts and tool schemas, which ties each result to the exact prompt version.
- Web search results and kNN embeddings are cached in `data/cache/`, so repeated runs read identical inputs.
- Stratified samples use the fixed seed 42.
- `logs/requirements_frozen.txt` records the exact package versions used.
