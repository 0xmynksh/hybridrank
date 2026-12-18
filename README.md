HYBRIDRANK
Local-first Hybrid Search and RAG Evaluation CLI in Python

WHAT IT IS
hybridrank is a lightweight, local-first command-line tool that indexes your
Markdown and text files, compares three retrieval methods side by side, and
measures search quality using standard Information Retrieval metrics.

- BM25 (sparse lexical search for exact keywords and rare terms)
- Dense Embeddings (all-MiniLM-L6-v2 semantic vector search)
- Hybrid Search (combines both using Reciprocal Rank Fusion: 1 / (k + rank))

Evaluation Metrics:
- Recall@K
- Mean Reciprocal Rank (MRR)

No paid APIs required. Runs locally on CPU.


HOW IT WORKS
1. chunker.py slices .md and .txt files into overlapping chunks.
2. retriever.py runs BM25Okapi, dense cosine similarity, and RRF fusion.
3. evaluator.py scores results with Recall@K and MRR.
4. cli.py provides the search and bench terminal commands.


CLONE AND RUN
1. Clone the repository:
   git clone https://github.com/0xmynksh/hybridrank.git
   cd hybridrank

2. Create and activate a virtual environment:
   python3 -m venv .venv
   source .venv/bin/activate

3. Install dependencies (CPU-friendly):
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
   pip install --no-cache-dir -r requirements.txt

4. Search local documents:
   PYTHONPATH=src python3 -m hybridrank.cli search "How do you merge rankings without normalizing scores?" --docs data/sample_docs --mode hybrid --top-k 3

5. Run the benchmark:
   PYTHONPATH=src python3 -m hybridrank.cli bench --docs data/sample_docs --eval-file data/eval_set.json --k 3

6. Run unit tests:
   PYTHONPATH=src pytest -v


AUTHOR
Mayank Chauhan (https://github.com/0xmynksh)
