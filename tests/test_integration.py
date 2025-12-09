"""Small integration test that ingests a sample legal-like document and runs a query against the RAG pipeline.
This test uses the integrated production app code and runs entirely in-process (no HTTP calls).
Requires: pytest
"""
from production_rag_flask_app_integrated import RAGPipeline

def test_ingest_and_query():
    p = RAGPipeline()
    sample = (
        "Section 1: The party of the first part shall deliver the goods within 30 days.\n"
        "Section 2: Liability is limited to the purchase price.\n"
        "Section 3: Governing law shall be the laws of California."
    )
    count = p.ingest_text(sample, source='test_doc')
    assert count > 0
    res = p.query('What is the delivery timeline?', top_k=5, rerank_k=3)
    assert 'answer' in res
    assert isinstance(res['answer'], str)
    assert len(res['retrieved']) > 0
