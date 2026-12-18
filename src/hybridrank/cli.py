import typer
from rich.console import Console
from rich.table import Table

from .chunker import load_directory
from .evaluator import evaluate_retriever, load_eval_set
from .retriever import HybridRetriever

app = typer.Typer(help="hybridrank: Local-first Hybrid RAG search and evaluation CLI.")
console = Console()


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query."),
    docs: str = typer.Option("data/sample_docs", help="Directory containing .md or .txt files."),
    mode: str = typer.Option("hybrid", help="Retrieval mode: bm25, dense, or hybrid."),
    top_k: int = typer.Option(3, help="Number of chunks to return."),
) -> None:
    """Search local documents using BM25, Dense, or Hybrid (RRF) retrieval."""
    chunks = load_directory(docs)
    if not chunks:
        console.print("[red]No documents found.[/red]")
        raise typer.Exit(code=1)

    retriever = HybridRetriever(chunks)
    if mode == "bm25":
        hits = retriever.search_bm25(query, top_k=top_k)
    elif mode == "dense":
        hits = retriever.search_dense(query, top_k=top_k)
    elif mode == "hybrid":
        hits = retriever.search_hybrid(query, top_k=top_k)
    else:
        console.print(f"[red]Unknown mode '{mode}'. Use bm25, dense, or hybrid.[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"hybridrank — Top {top_k} Results ({mode.upper()})")
    table.add_column("Rank", style="cyan", justify="right")
    table.add_column("Chunk ID", style="magenta")
    table.add_column("Score", style="green", justify="right")
    table.add_column("Snippet")

    for rank, (chunk, score) in enumerate(hits, start=1):
        snippet = chunk.text[:140] + ("..." if len(chunk.text) > 140 else "")
        table.add_row(str(rank), chunk.chunk_id, f"{score:.4f}", snippet)

    console.print(table)


@app.command()
def bench(
    docs: str = typer.Option("data/sample_docs", help="Directory containing .md or .txt files."),
    eval_file: str = typer.Option("data/eval_set.json", help="Path to ground-truth eval JSON."),
    k: int = typer.Option(3, help="Cutoff K for Recall@K and MRR."),
) -> None:
    """Benchmark BM25 vs. Dense vs. Hybrid retrieval."""
    chunks = load_directory(docs)
    eval_cases = load_eval_set(eval_file)
    retriever = HybridRetriever(chunks)

    modes = [
        ("BM25", retriever.search_bm25),
        ("Dense", retriever.search_dense),
        ("Hybrid (RRF)", retriever.search_hybrid),
    ]

    table = Table(title=f"hybridrank Benchmark (K={k}, Queries={len(eval_cases)})")
    table.add_column("Retriever", style="cyan")
    table.add_column(f"Recall@{k}", style="green", justify="right")
    table.add_column("MRR", style="magenta", justify="right")

    for label, fn in modes:
        metrics = evaluate_retriever(label, fn, eval_cases, k=k)
        table.add_row(metrics.mode, f"{metrics.recall_at_k:.3f}", f"{metrics.mrr:.3f}")

    console.print(table)


if __name__ == "__main__":
    app()
