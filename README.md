*This project has been created as part of the 42 curriculum by maqlil.*

# RAG Against the Machine

## Description

RAG Against the Machine is a local Retrieval-Augmented Generation (RAG)
system for answering questions about the vLLM 0.10.1 codebase and
documentation.

The system follows four main stages:

1.  **Indexing** --- discover and chunk Python and Markdown/text files,
    then build a persistent lexical index.
2.  **Retrieval** --- rank chunks relevant to a question using BM25.
3.  **Augmentation** --- reconstruct the retrieved source text and fit
    useful context into the model's token budget.
4.  **Generation** --- use `Qwen/Qwen3-0.6B` to produce an answer
    grounded in the retrieved context.

The mandatory implementation uses BM25 lexical retrieval. The project
also implements all five optional bonus features: semantic embeddings,
hybrid retrieval, incremental indexing, caching, and a local HTTP API.

## System Architecture

The main pipeline is:

``` text
data/raw/vllm-0.10.1/
        |
        v
   File discovery
        |
        v
+------------------+
|     Chunking     |
| Python / Markdown|
+------------------+
        |
        v
+------------------+
|   BM25 Indexer   |
+------------------+
        |
        +--------------------+
        |                    |
        v                    v
  BM25 index             Document map
        |                    |
        +---------+----------+
                  |
                  v
             Retrieval
                  |
                  v
             Augmentation
                  |
                  v
          Qwen/Qwen3-0.6B
                  |
                  v
        Pydantic JSON output
```

The bonus pipeline adds a semantic embedding index beside BM25. Hybrid
retrieval combines the lexical and semantic rankings using Reciprocal
Rank Fusion (RRF).

Important implementation modules include:

-   `src/chunking.py` --- Python and Markdown/text chunking.
-   `src/indexer.py` --- BM25 indexing and persistence.
-   `src/retrieval.py` --- loading indexes and lexical retrieval.
-   `src/augmentation.py` --- source conversion and context
    construction.
-   `src/generation.py` --- Qwen loading, prompting, and answer
    generation.
-   `src/evaluation.py` --- local recall evaluation.
-   `src/semantic_indexer.py` --- semantic embedding index.
-   `src/hybrid_retrieval.py` --- BM25 + semantic RRF retrieval.
-   `src/incremental_indexer.py` --- changed-file detection and partial
    re-indexing.
-   `src/cache.py` --- persistent query-cache helpers.
-   `src/api.py` --- local FastAPI interface.
-   `src/models.py` --- Pydantic data models.
-   `src/__main__.py` --- Python Fire CLI.

## Chunking Strategy

The corpus contains both source code and documentation, so the project
uses separate chunking strategies.

### Python

Python files are parsed with Python's `ast` module. Functions, classes,
methods, and other meaningful syntax structures are used as chunk
boundaries where possible. This preserves logical code units instead of
splitting functions at arbitrary line counts.

Large structures are reduced further when necessary so that every
retrievable source remains within the configured maximum chunk size.

### Markdown and Text

Markdown is primarily divided by section headings. Oversized sections
are progressively split at natural text boundaries, first using larger
paragraph boundaries and then smaller newline boundaries when required.

The default maximum chunk size is **2000 characters**, configurable
through:

``` bash
uv run python -m src index --max_chunk_size 2000
```

The maximum is important because the evaluator rejects retrieved sources
wider than 2000 characters.

## Retrieval Method

The mandatory retrieval algorithm is **BM25**.

During indexing, the project tokenizes chunks and computes the corpus
statistics needed by BM25. At query time, the question is tokenized and
scored against indexed chunks. The highest-scoring chunks are returned
as exact source locations containing:

-   `file_path`
-   `first_character_index`
-   `last_character_index`

Paths are preserved relative to the project root, for example:

``` text
data/raw/vllm-0.10.1/docs/features/lora.md
```

This is required because the evaluator compares paths verbatim.

The implementation supports both individual queries and batch retrieval
over a JSON dataset.

## Answer Generation

Retrieved source locations are converted back into source text and
assembled into a context for `Qwen/Qwen3-0.6B`.

The prompt instructs the model to answer from the supplied context
rather than relying on unsupported information. The language model
generates only the answer text; Python constructs the final structured
result and validates it with Pydantic.

The output follows the required `StudentSearchResultsAndAnswer`
structure.

## Data Models

The project implements the required Pydantic models:

-   `MinimalSource`
-   `UnansweredQuestion`
-   `AnsweredQuestion`
-   `RagDataset`
-   `MinimalSearchResults`
-   `MinimalAnswer`
-   `StudentSearchResults`
-   `StudentSearchResultsAndAnswer`

Internal implementation-specific structures are kept separate from the
evaluator-facing Pydantic output.

## Instructions

### Requirements

-   Python 3.10 or later
-   `uv`
-   Enough disk space for the vLLM corpus, Python environment, Hugging
    Face models, and generated indexes

Install dependencies from the repository root:

``` bash
uv sync
```

Alternatively, the required Makefile rule can be used:

``` bash
make install
```

The supplied vLLM corpus is expected under:

``` text
data/raw/vllm-0.10.1/
```

Question datasets follow this structure:

``` text
data/datasets/
├── AnsweredQuestions/
│   ├── dataset_code_public.json
│   └── dataset_docs_public.json
└── UnansweredQuestions/
    ├── dataset_code_public.json
    └── dataset_docs_public.json
```

Generated indexes are written under `data/processed/`.

### Build the lexical index

``` bash
uv run python -m src index --max_chunk_size 2000
```

### Search a single query

``` bash
uv run python -m src search \
  "How does vLLM handle prefix caching?" \
  --k 5
```

### Search a dataset

``` bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### Evaluate retrieval locally

``` bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The official defense score is produced by the provided moulinette, not
by this project.

### Answer a single query

``` bash
uv run python -m src answer \
  "How does vLLM handle prefix caching?" \
  --k 5
```

### Answer a dataset

``` bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Makefile

The project provides the required Makefile targets:

``` bash
make install
make run ARGS="search 'What is continuous batching?' --k 5"
make debug ARGS="search 'What is continuous batching?' --k 5"
make clean
make lint
```

`make lint` runs the required flake8 and mypy checks.

## Performance Analysis

The retrieval system was evaluated against the public vLLM 0.10.1 datasets using the official 42 moulinette. A source is considered correctly retrieved when its file path matches the reference and its character range overlaps with an Intersection over Union (IoU) of at least 0.05.

All evaluations used `k=5` and a maximum source length of 2000 characters.

### Mandatory Retrieval — BM25

| Metric | Measured result | Requirement | Status |
|---|---:|---:|---|
| Documentation Recall@5 | **87.00%** | ≥80% | PASS |
| Code Recall@5 | **55.56%** | ≥50% | PASS |
| Full BM25 indexing | 47.36 seconds | ≤300 seconds | PASS |
| Documentation batch retrieval | 8.32 seconds / 100 questions | ≤90 seconds / 200 questions | Within expected limit |
| Code batch retrieval | 8.27 seconds / 99 questions | ≤90 seconds / 200 questions | Within expected limit |
| Source and JSON validation | Valid | Valid output required | PASS |

### Bonus — Semantic and Hybrid Retrieval

The semantic index was constructed using `all-MiniLM-L6-v2`, with CUDA devices hidden during execution. Building the full semantic index took approximately 5 minutes and 23 seconds, including initial model downloading and setup.

Hybrid retrieval combines BM25 and semantic rankings using Reciprocal Rank Fusion (RRF). Two configurations were evaluated:

- **Equal-weight RRF (1:1):** BM25 and semantic retrieval contribute equally.
- **Weighted RRF (2:1):** BM25 receives twice the weight of semantic retrieval.

Therefore, **BM25 remains the default mandatory retrieval method**, while hybrid retrieval is retained as an optional extension. The bonus demonstrates combining lexical and semantic search, but does not claim improved recall on this evaluation corpus.

### Bonus — Caching Performance

Persistent query caching was tested by repeating an identical hybrid query.

| Execution | Wall-clock time |
|---|---:|
| First query (cache miss) | 8.873 seconds |
| Repeated query (cache hit) | 4.088 seconds |

The cached execution was approximately **2.17 times faster** and avoided reloading the semantic model.

Cache invalidation was also verified when the requested `k` changed and when the indexed corpus was modified.

### Observations

BM25 performed particularly well on this code-oriented corpus, where exact technical terminology, identifiers, and API names are important. Semantic retrieval provides an additional retrieval mechanism but does not guarantee higher recall.

These measurements demonstrate the importance of evaluating retrieval approaches empirically rather than assuming that a more complex method will perform better. Results may differ on unseen datasets or different hardware.

## Design Decisions

### BM25 for the mandatory baseline

BM25 was implemented as the mandatory lexical retrieval method because
it performs well on exact identifiers, API names, configuration options,
and terminology commonly found in a codebase.

It also provides a fast and explainable baseline without requiring a
neural model during mandatory retrieval.

### Stable source identifiers

Chunks are associated with stable identifiers derived from their file
path and character offsets. This makes persisted metadata, incremental
indexing, semantic vectors, and hybrid retrieval easier to coordinate.

### Exact source locations

The system keeps character offsets from the original corpus instead of
returning rewritten source text as evaluator-facing metadata. This
preserves compatibility with the required overlap-based evaluation.

### Separate internal and external representations

Runtime retrieval structures may contain chunk content, IDs, and scores,
while final outputs expose only the fields required by the Pydantic
models. This keeps retrieval convenient internally without polluting
evaluator-facing JSON.

### RRF for hybrid retrieval

BM25 and cosine similarity operate on different score scales. Instead of
directly adding incompatible scores, the bonus hybrid retriever uses
Reciprocal Rank Fusion to combine their rankings.

## Challenges Faced

### Choosing useful chunk boundaries

One of the main challenges was balancing chunk size and context. Very
small chunks can lose meaning, while large chunks introduce retrieval
noise and risk exceeding the evaluator's 2000-character limit.

Using AST-aware Python chunking and structure-aware Markdown chunking
provided more meaningful boundaries than fixed-size splitting alone.

### Improving code and documentation recall

Code questions and documentation questions behave differently. Exact
identifiers benefit lexical retrieval, while natural-language questions
may use different wording from the source. Retrieval was evaluated
repeatedly against both datasets rather than assuming one configuration
would work equally well for both.

### Maintaining exact paths and offsets

The evaluator requires exact corpus paths and overlapping character
ranges. Chunk construction therefore has to preserve source positions
carefully throughout indexing, persistence, retrieval, and JSON
serialization.

### Keeping persisted indexes consistent

Incremental and semantic indexing introduced multiple related artifacts.
Stable chunk IDs and explicit metadata were used to keep lexical
documents, semantic vectors, and source metadata aligned.

### Graceful error handling

CLI behavior was tested with missing files, malformed JSON, invalid
cache data, invalid semantic metadata, empty queries, and invalid API
input so expected user/data errors can be reported without uncontrolled
tracebacks.

## Bonus Features

All five bonus extensions are implemented.

### 1. Semantic Embeddings

A semantic index is built using the lightweight CPU-friendly
`all-MiniLM-L6-v2` sentence-transformer model.

Build and persist it with:

``` bash
uv run python -m src semantic_index
```

Embeddings are normalized and stored as NumPy arrays alongside chunk
metadata.

### 2. Hybrid Retrieval

Hybrid search combines BM25 and semantic rankings using Reciprocal Rank
Fusion.

``` bash
uv run python -m src hybrid_search \
  "How does vLLM handle prefix caching?" \
  --k 5
```

This allows exact lexical matches and semantic similarity to contribute
to the final ranking.

### 3. Incremental Indexing

Incremental indexing updates the BM25 and semantic indexes when
source files are added, modified, or deleted.

**Prerequisites**

Before using incremental indexing, initialize both indexes:

```bash
uv run python -m src index --max_chunk_size 2000

uv run python -m src semantic_index

A SHA-256 manifest tracks the state of corpus files.

When incremental indexing runs, files are classified as unchanged,
added, changed, or deleted. Only affected files require chunk/index
updates.

``` bash
uv run python -m src incremental_index
```

### 4. Caching

The project persists indexes to avoid rebuilding them for every query.

Hybrid query results are additionally cached using a key derived from
the query, requested `k`, and corpus-manifest fingerprint. Repeated
identical queries can therefore avoid repeated retrieval/model
initialization work while corpus changes invalidate old cache keys.

### 5. Local HTTP API

A local FastAPI application exposes the RAG system outside the CLI.

Start it with:

``` bash
uv run uvicorn src.api:app
```

The API exposes:

``` text
POST /search
POST /answer
```

Example request body:

``` json
{
  "query": "How does vLLM handle prefix caching?",
  "k": 5
}
```

Models and indexes are loaded during application startup and reused
between requests.

## Project Layout

The evaluation-compatible layout is:

``` text
.
├── src/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── datasets/
│   │   ├── UnansweredQuestions/
│   │   └── AnsweredQuestions/
│   └── output/
│       ├── search_results/
│       └── search_results_and_answer/
├── .flake8
├── .gitignore
├── Makefile
├── README.md
├── pyproject.toml
└── uv.lock
```

Large corpus files, model weights, generated indexes, and generated
outputs are not intended to be committed to the repository.

## Resources

Classic references and documentation used to understand the technologies
and concepts involved include:

-   Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25
    and Beyond*
-   Python documentation --- `ast`, file handling, typing, and
    standard-library utilities
-   Pydantic documentation --- structured validation and serialization
-   Python Fire documentation --- CLI construction
-   Hugging Face Transformers documentation --- local model loading and
    generation
-   Sentence Transformers documentation --- semantic embeddings
-   FastAPI documentation --- local HTTP API construction
-   vLLM documentation and source code --- the corpus indexed by this
    project
-   42 project subject --- required interfaces, models, evaluation
    constraints, and project structure

### Use of AI

AI tools were used as a learning and review assistant during
development. They were used to:

-   explain RAG, BM25, semantic retrieval, RRF, AST traversal, and
    related concepts;
-   help organize project documentation.


## Author

**maqlil** --- 42 Network / 1337
