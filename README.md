# Enterprise Knowledge RAG

**Type:** Educational portfolio prototype | **Business owner:** IT service desk / employee enablement

**Independent AI-assisted portfolio prototype.** Uses fictional or synthetic data; not a deployed commercial system or a claim of prior client work.

## Business problem

Retrieve relevant policy evidence and answer common internal questions without guessing.

## Data and scope

Seven fictional internal policy texts, seven in-scope questions and two unrelated questions.

## Architecture and implementation

TF-IDF cosine similarity (top-k); fixed threshold rejects irrelevant queries. Offline extractive answer or optional local Ollama exact-quote selection with validation.

```
Policy corpus → TF-IDF index → Retrieve top passages → Local LLM / extractive response → Quote validation → Cited answer
```

Source: [enterprise_rag.py](enterprise_rag.py)

## Run

From this repository root (Python 3.10+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run and test:

```bash
python run.py
python -m unittest -v
```

After configuring an installed local Ollama model (see Optional local LLM below):

```bash
python run.py --llm
```

The standard run uses the offline baseline and does not invoke an LLM.

## Evaluation

Offline retrieval top-1 7/7 and hit@3 7/7; unrelated questions abstained 2/2. Tiny fictional sample; model-backed answer quality not tested.

These results reflect simulated inputs only, not a production benchmark.

## Decision support and limitations

Return exact cited policy sentences or abstain and refer to policy owners.

## Path to production

Add real authorized policy corpus, metadata/permissions, chunking and embedding retrieval, evaluation with adversarial and ambiguous questions.

## Business impact and success measures

Track retrieval recall, citation accuracy, abstention, answer review time and user satisfaction.

These are proposed business KPIs, not measured commercial outcomes.

## Evaluation artifact

See [sample-results.json](sample-results.json) for the actual offline demo output. Metrics reflect the generated data only.

## Optional interactive demo

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

The Streamlit interface is provided for local use and was not runtime-tested.

## Optional local LLM

Install and run Ollama separately, with an instruction-following model already downloaded. Set its exact model tag:

```bash
export AI_LAB_OLLAMA_MODEL="YOUR_INSTALLED_MODEL_TAG"
python run.py --llm
```

This requires a local Ollama server on localhost. No external API or credentials. Offline fallback and mocked validation were tested; real LLM integration was not tested.

## Files

- `enterprise_rag.py`: model or workflow and synthetic fixtures
- `common.py`: shared helper functions
- `run.py`: standalone command-line demo
- `test_project.py`: automated validation
- `app.py`: optional Streamlit interface
- `sample-results.json`: reproducible offline evaluation
