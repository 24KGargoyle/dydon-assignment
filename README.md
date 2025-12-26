# DYDON AI – Technical Assignment

This repository contains solutions for the DYDON AI technical assignment:

## 1. EPC vs Non-EPC Visual Differentiation
A visual-only similarity scoring function to distinguish EPC documents from non-EPC documents using layout and structural features.

- No textual or semantic extraction used
- Based on SSIM and visual similarity
- Strong score separation achieved

## 2. Retrieval-Augmented Generation (HyDE + RAG-Fusion)
A lightweight, CPU-friendly RAG pipeline inspired by HyDE and RAG-Fusion techniques.

### Features
- PDF ingestion and chunking
- Fast embeddings using Sentence-Transformers
- FAISS-based retrieval
- Hypothetical Document Embeddings (HyDE)
- Reciprocal Rank Fusion (RRF)
- Context-grounded answer generation with citations

### Models Used
- Embeddings: `all-MiniLM-L6-v2`
- Generation: `google/flan-t5-small`

### Tested Environment
- Windows 11
- Python 3.10+
- CPU-only (no CUDA dependency)

