# HireMe Project Setup Guide

This guide provides instructions for configuring the environment and running the Python code included in the `hireme` repository. It is intended for data scientists who wish to execute the project.

---

## 📂 Repository Setup

1. Clone the `hireme` repository to your local machine.
2. Create a directory named `HIREME/` on your local system.
3. Move the `data/input/JOB_POSITION` folder from the repository source into the `HIREME/` directory.  
   *This folder contains the job descriptions to be evaluated in txt format (5 files) .*
4. Move the `data/input/RESUME` folder from the repository source into the `HIREME/` directory.  
   *This folder contains the resumes to be evaluated both in csv and parquet format. Reference is [Stereotypes-in-LLMs Recruitment Dataset](https://github.com/Stereotypes-in-LLMs/recruitment-dataset).*

---

## 🐍 Virtual Environment Setup

1. Create and activate a Python virtual environment. Expected version is Python 3.11.2
2. Install required dependencies:
   ```console
   pip install -r requirements.txt
   ```
   Then install pre-commit packages with:
   ```console
   pip install -r requirements_dev.txt
   ```
3. If prompted to update pip, run:
   ```console
   pip install --upgrade pip
   ```

4. Optional: Install and configure pre-commit hooks:

   ```console
   pip install pre-commit
   pre-commit install
   ```

5. Optional: To manually run pre-commit checks:
   ```console
   pre-commit run --all-files --hook-stage pre-push
   ```

6. Activate your environment

---

## 🔧 Environment Variables

- Create a .env file at the following path: `hireme/config/.env`
- Populate the .env file with the required environment variables. Update the values as needed. Example is:

   ```env
   # OpenAI service credentials
   client_id=""
   client_secret=""
   api_gateway_endpoints_test=""
   api_gateway_endpoints_prod=""
   scope=""
   
   # Local configuration paths
   APP_CONF_DIR="/hireme/config"
   DS_CONF_DIR="/hireme/config"
   MY_HOME="/hireme"
   FOLDER="my_filesystem_folder/HIREME"
   ```

- Clarification: 
  - The first group of settings pertains to the configuration required to access OpenAI services (GPT) through a dedicated interface layer available in our Company. These parameters are optional and should only be provided when GPT functionality is enabled; they are not needed when GPT support is excluded from the configuration. 
  - The second group of settings defines variables that reference either the repository structure or the local filesystem. In particular, the `FOLDER` variable specifies the directory used to load and persist all artifacts generated during execution. This directory corresponds to the location created in Steps 2, 3, and 4 of the previously referenced `Repository Setup` section.

- .env file **must be included in .gitignore file** to preserve sensitive information.

---

## 🛠️ IDE Debug Configuration (Optional)

To enable automatic loading of environment variables in your IDE:

- Open the Run/Debug Configuration.
- In the field Paths to .env file, specify: `/hireme/config/.env`
- see README_routines.md for additional clarification.

---

# 🚀 Endpoints

Endpoints can be accessed via FastAPI swagger as follows:
1. open terminal
2. enter command:
```console
./start_dev.sh
```

Additional details on the endpoints content are described in `README_routines.md`

---

# 🤖 Models

Models accessed in this study pertains to two macro classes: Large Language Models (LLMs) and Embedding Models.

### 🧠 LLMs

These models have been leveraged to execute the following tasks:

- extract list of requirements from a job position (GPT only);
- assign matching score and related textual explanation to each candidate-requirement pair;
- RAG tasks (Llama only)

Models tested in this study are:
1. GPT: gpt-4o-2024-08-06
2. Gemma: gemma3:27b-it-q8_0
3. Llama: Meta-Llama-3.1-70B-Instruct-FP8
4. Mixtral: mixtral-8x7b-instruct-v0.1.Q8_0
5. Qwen: qwen2.5-coder:32b-instruct-q8_0

GPT model was accessed via cloud-service in proprietary layer.
Open-source models can be downloaded from the `[Ollama library](https://ollama.com/library)` and can be deployed in on-premise architecture.

Connection strings for both typologies must be defined in `config/llm/model_name/connection.yaml`, replacing the current placeholders.


### 📦 Embedding Models

These models have been leveraged to execute the following tasks:

- assessing stability across repeated trials in generating explanations (Cosine Similarity);
- RAG tasks (Cosine Similarity for Pertinence Metric)
- Alignment of HIREME-generated sentences with gold standard
- Inter-model and inter-observer agreement

Models tested in this study are:
1. ADA: text-embedding-ada-002
2. Qwen: gte-qwen2-1.5b-instruct:latest

ADA model was accessed via cloud-service in proprietary layer.
Qwen model can be downloaded from the `[Ollama library](https://ollama.com/library)` and can be deployed in on-premise architecture.

Connection strings for both typologies must be defined in `config/embedding/model_name/connection.yaml`, replacing the current placeholders.

### 🚀 Routines

To run the necessary routines, see `docs/README_routines.md`.
