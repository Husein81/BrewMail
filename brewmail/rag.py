"""RAG over the BrewMail docs. Importing this module does no work: no API key, no network,
no disk. Call retriever.build() (dev) or retriever.load() (serving) once at startup.

Deploy step:  python -m brewmail.rag build   (embeds the docs into chroma_db/)
"""
import logging
import re
import sys
from pathlib import Path
import chromadb
from google.genai import types
from typing import Literal
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from brewmail import llm
from brewmail.messages import NO_INFO_REPLY
from brewmail.config import (
    CHROMA_PATH, COLLECTION_NAME, DOCS_DIR, GENERATION_MODEL,
    MIN_SIMILARITY, RETRIEVAL_MIN_SIMILARITY, RETRIEVAL_TOP_K,
)

log = logging.getLogger(__name__)

# If the rerank call fails, answer from the top retrieval hits instead of failing the turn.
# Evals set this False so a broken reranker shows up as a failure, not a silent downgrade.
RERANK_FALLBACK = True


class RerankedResult(BaseModel):
    chunk_id: str
    relevance_score: Literal["HIGHLY_RELEVANT", "SOMEWHAT_RELEVANT", "NOT_RELEVANT"]
    reasoning: str


class RerankResponse(BaseModel):
    ranked_results: list[RerankedResult]

RERANK_PROMPT = """
You are a re-ranker for a RAG retrieval system. You will receive a user QUESTION
and a list of CANDIDATE_CHUNKS, each with an id.

For each chunk, decide how relevant it is to the question:
- HIGHLY_RELEVANT: directly answers the question or contains the key fact needed.
- SOMEWHAT_RELEVANT: topically adjacent but not the primary answer.
- NOT_RELEVANT: on a different topic or only superficially overlapping.

Return results for every chunk id, in the ORIGINAL order you received them.
Base your judgment only on the chunk text and the question. Do not use outside knowledge.
"""

def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Re-score candidates with the LLM; return them sorted by relevance."""
    if not candidates:
        return []

    candidate_block = "\n\n".join(
        f"--- CHUNK {c['id']} ---\n"
        f"[{c['doc_type']}] {c['doc_title']} — {c['section']}\n"
        f"{c['content']}"
        for c in candidates
    )
    prompt = f"QUESTION: {query}\n\nCANDIDATE_CHUNKS:\n{candidate_block}"

    try:
        response = llm.generate(
            prompt,
            types.GenerateContentConfig(
                system_instruction=RERANK_PROMPT,
                response_mime_type="application/json",
                response_schema=RerankResponse,
                temperature=0.0,
            ),
        )
        parsed = response.parsed
        if parsed is None:
            raise ValueError("rerank response did not match the schema")
    except (llm.LLMUnavailable, ValueError) as e:
        if not RERANK_FALLBACK:
            raise
        log.warning("rerank unavailable (%s); using top retrieval hits instead", e)
        return _rerank_fallback(candidates)

    rank_order = {
        "HIGHLY_RELEVANT": 2,
        "SOMEWHAT_RELEVANT": 1,
        "NOT_RELEVANT": 0,
    }
    scored = []
    by_id = {c["id"]: c for c in candidates}
    for r in parsed.ranked_results:
        if r.chunk_id not in by_id:
            continue  # model hallucinated an id — skip
        chunk = by_id[r.chunk_id]
        scored.append({
            **chunk,
            "rerank_label": r.relevance_score,
            "rerank_rank": rank_order[r.relevance_score],
            "rerank_reasoning": r.reasoning,
        })

    # Keep only HIGHLY/SOMEWHAT; drop NOT_RELEVANT entirely.
    scored = [s for s in scored if s["rerank_rank"] > 0]
    scored.sort(key=lambda x: (-x["rerank_rank"], -x.get("rrf_score", x.get("score", 0))))  
    
    return scored


def _rerank_fallback(candidates: list[dict]) -> list[dict]:
    """No reranker: keep the best 3 by retrieval score, labelled SOMEWHAT_RELEVANT so the
    callers' selection (HIGHLY first, fill to 3 with SOMEWHAT) takes exactly those."""
    best = sorted(candidates, key=lambda c: -c.get("rrf_score", c.get("score", 0)))[:3]
    return [{**c, "rerank_label": "SOMEWHAT_RELEVANT", "rerank_rank": 1,
             "rerank_reasoning": "reranker unavailable; ordered by retrieval score"} for c in best]


def chunk_markdown(filepath: str) -> list[dict]:
    text = Path(filepath).read_text(encoding="utf-8")
    title_match = re.match(r"^#\s+(.+)$", text, re.MULTILINE)
    doc_title = title_match.group(1).strip() if title_match else Path(filepath).stem

    sections = re.split(r"\n(?=##\s)", text)
    chunks = []
    for i, section in enumerate(sections):
        s = section.strip()
        if s.startswith("#") and not s.startswith("##"):
            continue
        section_title = s.split("\n")[0].lstrip("#").strip() if s.startswith("##") else "Overview"
        chunks.append({
            "id": f"{Path(filepath).stem}-{i}",
            "doc_title": doc_title,
            "section": section_title,
            "content": s,
            "source_file": filepath,
        })
    return chunks


def load_all_docs(docs_dir: str = DOCS_DIR) -> list[dict]:
    all_chunks = []
    for md_file in sorted(Path(docs_dir).glob("*.md")):
        all_chunks.extend(chunk_markdown(str(md_file)))
    return all_chunks


# ------------------------------------------------------------------
# INDEX + RETRIEVAL: Chroma (semantic) + BM25 (keyword), owned by a Retriever
# ------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Minimal tokenization: lowercase, split on non-word chars, drop empties."""
    return [t for t in re.split(r"\W+", text.lower()) if t]


def classify_doc_type(doc_title: str) -> str:
    """Tiny heuristic: label chunks by what kind of doc they came from.
    In a real system this would be metadata authored upstream."""
    t = doc_title.lower()
    if "policy" in t or "cancellation" in t or "refund" in t:
        return "policy"
    if "origin" in t or "selection" in t:
        return "catalog"
    if "delivery" in t or "shipping" in t:
        return "operations"
    return "other"


def reciprocal_rank_fusion(
    semantic_hits: list[dict],
    keyword_hits: list[dict],
    k: int = 60,
) -> list[dict]:
    """Combine two ranked lists by RRF. Returns hits sorted by combined rank."""
    rrf_scores = {}
    by_id = {}

    for rank, hit in enumerate(semantic_hits):
        hid = hit["id"]
        rrf_scores[hid] = rrf_scores.get(hid, 0) + 1 / (k + rank + 1)
        by_id[hid] = {**hit, "semantic_rank": rank + 1}

    for rank, hit in enumerate(keyword_hits):
        hid = hit["id"]
        rrf_scores[hid] = rrf_scores.get(hid, 0) + 1 / (k + rank + 1)
        if hid in by_id:
            by_id[hid]["keyword_rank"] = rank + 1
        else:
            by_id[hid] = {**hit, "keyword_rank": rank + 1}

    merged = []
    for hid, rrf in sorted(rrf_scores.items(), key=lambda x: -x[1]):
        chunk = by_id[hid]
        chunk["rrf_score"] = rrf
        merged.append(chunk)
    return merged


class Retriever:
    """Owns the Chroma collection and the BM25 index. Nothing happens until you call
    build() (embeds any missing chunks, then loads) or load() (loads an existing index).

    Deploy time: build() once, so the first user request never pays for embedding.
    Serving:     load() at startup; it fails loudly if the index is empty.
    """

    def __init__(self, chroma_path: str = CHROMA_PATH, docs_dir: str = DOCS_DIR,
                 collection_name: str = COLLECTION_NAME, chroma_client=None):
        self.chroma_path = chroma_path
        self.docs_dir = docs_dir
        self.collection_name = collection_name
        self._chroma = chroma_client            # injectable (tests use an in-memory client)
        self.collection = None
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._bm25_texts: list[str] = []
        self._bm25_metas: list[dict] = []

    @property
    def ready(self) -> bool:
        return self._bm25 is not None

    def _open_collection(self):
        if self.collection is None:
            if self._chroma is None:
                self._chroma = chromadb.PersistentClient(path=self.chroma_path)
            self.collection = self._chroma.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},  # so distances are cosine, not L2
            )
        return self.collection

    def _require_ready(self) -> None:
        if not self.ready:
            raise RuntimeError("Retriever is not loaded. Call retriever.build() or retriever.load() "
                               "at startup (deploy step: python -m brewmail.rag build).")

    def build_index(self) -> None:
        """Embed every chunk not yet in Chroma and store it. Idempotent: safe to re-run."""
        collection = self._open_collection()
        chunks = load_all_docs(self.docs_dir)
        existing_ids = set(collection.get()["ids"])

        to_add = [c for c in chunks if c["id"] not in existing_ids]
        if not to_add:
            print(f"Index already contains {len(existing_ids)} chunks. Nothing to add.")
            return

        print(f"Embedding {len(to_add)} new chunks...")
        ids, embeddings, documents, metadatas = [], [], [], []
        for chunk in to_add:
            text_to_embed = f"{chunk['doc_title']} — {chunk['section']}\n\n{chunk['content']}"
            ids.append(chunk["id"])
            embeddings.append(llm.embed(text_to_embed))
            documents.append(chunk["content"])
            metadatas.append({
                "doc_title": chunk["doc_title"],
                "section": chunk["section"],
                "doc_type": classify_doc_type(chunk["doc_title"]),
                "source_file": chunk["source_file"],
            })

        collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
        print(f"Added {len(to_add)} chunks. Collection now has {collection.count()} total.")

    def load(self) -> None:
        """Open the existing index and build the in-memory BM25 side. No embedding calls."""
        collection = self._open_collection()
        all_data = collection.get(include=["documents", "metadatas"])
        if not all_data["ids"]:
            raise RuntimeError(f"Index '{self.collection_name}' is empty. "
                               "Run: python -m brewmail.rag build")
        # Enrich each doc text with its title and section so BM25 can match keywords in
        # those too (e.g. "DHL" lives only in the body, "Cancellation" only in some titles).
        enriched = [f"{m.get('doc_title', '')} {m.get('section', '')} {t}"
                    for m, t in zip(all_data["metadatas"], all_data["documents"])]
        self._bm25 = BM25Okapi([tokenize(t) for t in enriched])
        self._bm25_ids = all_data["ids"]
        self._bm25_texts = all_data["documents"]
        self._bm25_metas = all_data["metadatas"]
        print(f"[INDEX READY] {len(self._bm25_ids)} chunks in '{self.collection_name}' (BM25 + vectors)")

    def build(self) -> None:
        """build_index() then load(): what dev entry points call."""
        self.build_index()
        self.load()

    def retrieve(self, query: str, top_k: int = 2, where: dict | None = None,
                 min_similarity: float = MIN_SIMILARITY) -> list[dict]:
        """Chroma query, converted back to a similarity-sorted list."""
        self._require_ready()
        query_vec = llm.embed(query)
        kwargs = {"query_embeddings": [query_vec], "n_results": top_k}
        if where:
            kwargs["where"] = where
        results = self.collection.query(**kwargs)

        # Chroma wraps every list in an outer list for batched queries. Unwrap.
        ids = results["ids"][0]
        distances = results["distances"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        hits = []
        for i in range(len(ids)):
            similarity = 1 - distances[i]  # convert cosine distance → similarity
            if similarity < min_similarity:
                continue
            hits.append({
                "id": ids[i],
                "doc_title": metadatas[i]["doc_title"],
                "section": metadatas[i]["section"],
                "doc_type": metadatas[i].get("doc_type", "unknown"),
                "content": documents[i],
                "score": similarity,
            })
        return hits

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        """Return the top_k chunks by BM25 score."""
        self._require_ready()
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            zip(self._bm25_ids, scores, self._bm25_texts, self._bm25_metas),
            key=lambda x: x[1],
            reverse=True,
        )
        hits = []
        for chunk_id, score, text, meta in ranked[:top_k]:
            if score <= 0:  # BM25 can return 0 for no term matches
                continue
            hits.append({
                "id": chunk_id,
                "doc_title": meta.get("doc_title", ""),
                "section": meta.get("section", ""),
                "doc_type": meta.get("doc_type", "unknown"),
                "content": text,
                "bm25_score": float(score),
            })
        return hits

    def hybrid_retrieve(self, query: str, top_k: int = 10, where: dict | None = None,
                        min_similarity: float = 0.4) -> list[dict]:
        """Semantic + keyword, fused with RRF."""
        semantic = self.retrieve(query, top_k=top_k, where=where, min_similarity=min_similarity)
        keyword = self.bm25_search(query, top_k=top_k)

        # Metadata filter has to be applied manually to the BM25 side,
        # because rank_bm25 doesn't know about Chroma metadata.
        if where:
            keyword = [
                h for h in keyword
                if all(h.get("doc_type") == v if k == "doc_type" else True
                       for k, v in where.items())
            ]

        merged = reciprocal_rank_fusion(semantic, keyword)
        return merged[:top_k]


# The default retriever the rest of the app uses. Still inert until build()/load().
retriever = Retriever()


def retrieve(query: str, top_k: int = 2, where: dict | None = None,
             min_similarity: float = MIN_SIMILARITY) -> list[dict]:
    return retriever.retrieve(query, top_k=top_k, where=where, min_similarity=min_similarity)


def bm25_search(query: str, top_k: int = 10) -> list[dict]:
    return retriever.bm25_search(query, top_k=top_k)


def hybrid_retrieve(query: str, top_k: int = 10, where: dict | None = None,
                    min_similarity: float = 0.4) -> list[dict]:
    return retriever.hybrid_retrieve(query, top_k=top_k, where=where, min_similarity=min_similarity)


# ------------------------------------------------------------------
# GENERATION (unchanged from last lesson)
# ------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a customer support agent for BrewMail, a coffee subscription service.

Answer the user's question using ONLY the information in the DOCUMENTATION section below.
If the documentation does not contain the answer, say:
"I don't have that information. Please contact support@brewmail.com."

Do NOT use any information outside the DOCUMENTATION section.
Do NOT invent facts, policies, prices, or product details.
When you make a specific claim, cite the document title in brackets like [Refund Policy — 14-Day Window].

Keep answers concise. For factual questions, give the direct answer in 1-2 sentences.
Do not reproduce entire doc paragraphs verbatim unless the user explicitly asks for the full text.

You MAY make clear logical inferences from the documentation.
Only refuse when the docs do not contain the information needed for the inference.
"""


def answer(user_question: str, where: dict | None = None, use_hybrid=False, use_rerank=True) -> str:
    if use_hybrid:
        candidates = hybrid_retrieve(user_question, top_k=RETRIEVAL_TOP_K, where=where,
                                     min_similarity=RETRIEVAL_MIN_SIMILARITY)
    else:
        candidates = retrieve(user_question, top_k=RETRIEVAL_TOP_K, where=where,
                              min_similarity=RETRIEVAL_MIN_SIMILARITY)
    if not candidates:
        return NO_INFO_REPLY

    label = "HYBRID" if use_hybrid else "SEMANTIC"
    print(f"\n  [{label}] {len(candidates)} candidates")
    for c in candidates:
        if use_hybrid:
            sem = c.get("semantic_rank", "-")
            kw = c.get("keyword_rank", "-")
            print(f"    rrf={c['rrf_score']:.4f}  sem#{sem} kw#{kw}  {c['doc_title']} — {c['section']}")
        else:
            print(f"    sim={c['score']:.4f}  {c['doc_title']} — {c['section']}")

    if use_rerank:
        reranked = rerank(user_question, candidates)
        highly = [r for r in reranked if r["rerank_label"] == "HIGHLY_RELEVANT"]
        somewhat = [r for r in reranked if r["rerank_label"] == "SOMEWHAT_RELEVANT"]
        # Keep every HIGHLY chunk (capped at 5), fill up to 3 with SOMEWHAT.
        reranked = highly[:5] + somewhat[:max(0, 3 - len(highly))]
        print(f"  [RERANKED → {len(reranked)}]")
        for r in reranked:
            print(f"    [{r['rerank_label']}]  {r['doc_title']} — {r['section']}")
            print(f"       reason: {r['rerank_reasoning']}")
    else:
        reranked = candidates[:3]

    if not reranked:
        return NO_INFO_REPLY

    doc_section = "\n\n".join(
        f"### {h['doc_title']} — {h['section']}\n{h['content']}" for h in reranked
    )
    prompt = f"DOCUMENTATION:\n{doc_section}\n\nUSER QUESTION: {user_question}"

    response = llm.generate(
        prompt,
        types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.0),
    )
    return response.text
# ------------------------------------------------------------------
# Try it
# ------------------------------------------------------------------

questions = [
    ("How long can I pause my subscription for?", None),
    ("Do you ship coffee from Vietnam?", None),
    ("What's your refund policy?", None),
    ("What coffee origins does BrewMail ship?", None),
    ("Can I return a bag of coffee I didn't like after 30 days?", None),
    ("What's the capital of France?", None),
    ("Can I pause my subscription for 6 months?", None),
    ("What flavors of tea do you offer?", None),
    # New: metadata-filtered queries
    ("How does cancellation work?", {"doc_type": "policy"}),
    ("How does cancellation work?", {"doc_type": "catalog"}),  # should find nothing — wrong filter
    ("Where can I check the status of my DHL shipment?", None),
    ("How do I use the Pause Subscription button?", None),
]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if sys.argv[1:] == ["build"]:      # deploy step: embed the docs, then stop
        retriever.build()
        raise SystemExit(0)
    retriever.build()
    for q, where in questions:
        print(f"\n{'='*70}")
        print(f"Q: {q}")
        if where:
            print(f"   filter: {where}")
        print(f"{'='*70}")
        print(f"A: {answer(q, where=where)}")