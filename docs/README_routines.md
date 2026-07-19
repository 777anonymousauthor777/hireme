# ROUTINES

The HIREME framework comprises three primary computational routines:
1. **hireme**
2. **gold_standard_generation**
3. **gold_standard_benchmarking**

---

## 1. HIREME

Requirements: folders JOB_POSITIONS and RESUME already created as mentioned in 1_README_setup.md.

This routine orchestrates the full evaluation pipeline and performs the following tasks:

1. **Dataset preparation** – Constructs the evaluation dataset by pairing candidate résumés with job requirements.  
2. **Matching** – Applies an ensemble of large language models (up to five) to score each candidate–requirement pair and generate explanatory justifications.  
3. **Stability assessment** – Evaluates the consistency of model-generated scores and explanations across repeated trials.  
4. **Retrieval-augmented generation (RAG) evaluation** – Examines the model’s ability to execute RAG-related tasks, including verification of relevance and factual grounding.  
5. **Consensus analysis** – Measures inter-model agreement within the ensemble.  

### Configuration Files

| File | Purpose |
|------|--------|
| `config/routines/hireme.yaml` | Global settings, including job role and requirements |
| `config/routines/dataset_preparation.yaml` | Dataset generation parameters, including number of candidates |
| `config/routines/matching.yaml` | LLM selection and number of repeated trials for stability metrics |
| `config/routines/stability.yaml` | Stability evaluation settings |
| `config/routines/rag.yaml` | RAG-task evaluation parameters |
| `config/routines/consensus.yaml` | Consensus-analysis parameters |

### Execution

- **Script:** call `hireme_main` in `core/routines/hireme.py` ---> recommended for nicer logger and avoid timeout issues.
- **API:** endpoints in `api/routers/v1/endpoints.py`  
  - `run_all_tasks` – executes steps 1–5  
  - `run_selected_tasks` – executes a chosen subset  

**Output location:** results are stored in the directory referenced by `FOLDER` in `.env`.

---

## 2. GOLD STANDARD GENERATION

This routine extracts a stratified sample of candidate–requirement pairs for expert human annotation.  
Stratification dimensions:

1. **Job position**
2. **Model-ensemble consensus level**

This design ensures coverage across domains and agreement levels. Expert evaluations constitute the gold-standard dataset, which is subsequently used to compute:

- Accuracy
- Text similarity
- Inter-annotator agreement

### Execution

- **Script:** call `gold_standard_generation` in `core/routines/gold_standard_generation.py`
- **API:** endpoint `gold_standard_generation` in `api/routers/v1/endpoints.py`

---

## 3. GOLD STANDARD BENCHMARKING

This routine evaluates the performance of HIREME by comparing its outputs against the expert-annotated gold standard.

### Qualitative evaluation dimensions

1. Relevance  
2. Completeness  
3. Depth of reasoning  
4. Linguistic naturalness  

### Quantitative metrics

1. Similarity between expert annotators  
2. Agreement between expert annotators  
3. Accuracy of HIREME scores relative to experts  
4. Ablation study on ensemble contribution  
5. Text similarity between model-generated and expert explanations  

### Execution

- **Script:** call `gold_standard_benchmarking` in `core/routines/gold_standard_benchmarking.py`
- **API:** endpoint `gold_standard_benchmarking` in `api/routers/v1/endpoints.py`

---
