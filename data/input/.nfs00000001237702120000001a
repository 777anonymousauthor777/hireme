# Dataset Description

> A hybrid corpus pairing real-world job advertisements with an open-access, English-language candidate pool, constructed to support reproducible research on recruitment-related language technologies.

---

## 1. Overview

This dataset comprises two complementary components: **(i)** genuine job advertisements published by the Company, and **(ii)** a curated subset of publicly available candidate résumés. By pairing authentic hiring requirements with an independently sourced applicant pool, the dataset supports controlled, reproducible experimentation while preserving ecological validity — that is, the job postings are not synthetic or templated, but reflect real labor-market demand.

---

## 2. Data Provenance

### 2.1 Job Positions

The job positions included in this dataset are sourced from real-world advertisements published by the Company. No synthetic or paraphrased postings are used; all listings reflect genuine, market-published hiring requirements.

### 2.2 Résumés

Candidate curricula vitae (CVs) are drawn from the open-access **Stereotypes-in-LLMs Recruitment Dataset**, made available at:

- Source repository: [`Stereotypes-in-LLMs/recruitment-dataset`](https://github.com/Stereotypes-in-LLMs/recruitment-dataset)
- Data subset employed: [English candidate profiles](https://huggingface.co/datasets/lang-uk/recruitment-dataset-candidate-profiles-english)

The scope of this study is restricted to **English-speaking candidates**, as provided in the subset referenced above. Candidates are further filtered according to a single inclusion criterion:

> **Inclusion criterion.** A candidate profile is retained if and only if the position sought by the candidate corresponds to one of the positions advertised by the Company (Section 2.1).

Parquet files reported in `data/input/RESUME` reproduce the original aforementioned dataset.

---

## 3. Résumé Preprocessing Pipeline

The source `CV` field, as originally distributed, is a concatenation of three sub-fields: `HIGHLIGHTS`, `MOREINFO`, and `LOOKING FOR`. To align the data with the objectives of this study, the following transformation pipeline is applied:

| Step | Operation | Rationale |
|:---:|---|---|
| 1 | Decompose the original `CV` field into its constituent sub-fields (`HIGHLIGHTS`, `MOREINFO`, `LOOKING FOR`) | Enables selective retention of relevant content |
| 2 | Discard the `LOOKING FOR` sub-field | Not relevant to the research objectives; its removal additionally reduces the computational cost of the generative AI (GenAI) component |
| 3 | Concatenate `HIGHLIGHTS` and `MOREINFO`, in sorted order | Yields a canonical, deterministic `RESUME` field for downstream processing |

The resulting `RESUME` column constitutes the sole textual representation of each candidate used in subsequent stages of the pipeline.

---

## 4. Reproducibility Statement

For **facility of reproducibility**, we provide a **pre-prepared artifact** — a ready-to-use, fully processed snapshot of the dataset described above — alongside this repository, so that downstream users need not repeat the filtering and preprocessing steps described in Section 3.

It should be emphasized, however, that the reported experimental results are **independent of the specific sample instantiation**. The pre-prepared artifact is offered strictly as a convenience for replication and verification; it does not constitute a precondition for the validity of the findings, which hold irrespective of the particular sample drawn from the underlying candidate pool.