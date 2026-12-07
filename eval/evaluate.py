"""Retrieval evaluation: Hit@K and MRR across chunk sizes, overlaps and K values.

A question is a *hit* at K when one of the Top-K retrieved chunks comes from the
expected source and, if ``expected_phrase`` is given, also contains that phrase.

Usage (needs GEMINI_API_KEY because it embeds with the real embedding model):

    python -m eval.evaluate --docs data/samples --testset eval/testset.json \\
        --chunk-sizes 300 600 1000 --overlaps 0 100 200 --ks 1 3 5

Results are printed as a table and written to eval/results.csv.
"""

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

from app.config import get_settings
from app.gemini import Embedder, GeminiEmbedder
from app.ingestion import build_chunks, extract_pages
from app.vectorstore import VectorStore


def first_hit_rank(results, expected_source: str, phrase: str | None) -> int | None:
    for rank, chunk in enumerate(results, start=1):
        if chunk.source != expected_source:
            continue
        if phrase and phrase.lower() not in chunk.text.lower():
            continue
        return rank
    return None


def evaluate_config(
    pdfs: list[Path], testset: list[dict], embedder: Embedder, chunk_size: int, overlap: int, ks: list[int]
) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStore(tmp, embedder, "eval")
        total_chunks = 0
        for pdf in pdfs:
            chunks = build_chunks(pdf.name, extract_pages(pdf), chunk_size, overlap)
            total_chunks += store.add_chunks(chunks)

        ranks = []
        for case in testset:
            results = store.search(case["question"], k=max(ks))
            ranks.append(first_hit_rank(results, case["expected_source"], case.get("expected_phrase")))

    row = {"chunk_size": chunk_size, "overlap": overlap, "chunks": total_chunks}
    for k in ks:
        row[f"hit@{k}"] = round(sum(1 for r in ranks if r is not None and r <= k) / len(ranks), 3)
    row["mrr"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", type=Path, default=Path("data/samples"))
    parser.add_argument("--testset", type=Path, default=Path("eval/testset.json"))
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--overlaps", type=int, nargs="+", default=[0, 100, 200])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--out", type=Path, default=Path("eval/results.csv"))
    args = parser.parse_args()

    settings = get_settings()
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)
    pdfs = sorted(args.docs.glob("*.pdf"))
    testset = json.loads(args.testset.read_text())
    if not pdfs or not testset:
        raise SystemExit("Need at least one PDF and one test question.")

    rows = []
    for size, overlap in itertools.product(args.chunk_sizes, args.overlaps):
        if overlap >= size:
            continue
        row = evaluate_config(pdfs, testset, embedder, size, overlap, args.ks)
        rows.append(row)
        print(row)

    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda r: (r[f"hit@{args.ks[len(args.ks) // 2]}"], r["mrr"]))
    print(f"\nBest config by Hit@{args.ks[len(args.ks) // 2]}, then MRR: {best}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
