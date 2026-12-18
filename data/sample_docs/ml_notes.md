# Retrieval and Machine Learning Notes

BM25 is a sparse lexical ranking algorithm based on term frequency and inverse document frequency. It excels at exact keyword matches, product codes, and rare identifiers.

Dense retrieval encodes queries and documents into continuous vector embeddings using transformer models such as all-MiniLM-L6-v2. It captures semantic similarity even when exact words do not overlap.

Reciprocal Rank Fusion (RRF) combines ranked lists from multiple retrievers using the formula 1 / (k + rank). It avoids needing to normalize incompatible raw scores between BM25 and cosine similarity.

Mean Reciprocal Rank (MRR) measures how high the first relevant document appears in the search results. If the first relevant chunk is at rank 2, the reciprocal rank is 0.5.

Recall@K checks whether at least one relevant chunk appears within the top K retrieved documents. High recall in retrieval is critical before passing context to a large language model.
