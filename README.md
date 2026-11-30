# FTEC5660 Homework 4 Solution

## Homework 4 solution

### Pipeline

```mermaid
graph TD
    A[HTML Documents] --> B[table_to_text]
    B --> C[chunk_document with metadata]
    C --> D[build_index BM25]
    E[Question] --> F[parse_query]
    F --> G[retrieve with metadata filter + boost]
    D --> G
    G --> H[generate answer or NOT_FOUND]
