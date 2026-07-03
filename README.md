# Gen Z Slang RAG System

A Retrieval-Augmented Generation (RAG) system that explains Gen Z slang
terms by grounding an LLM's responses in a curated slang dictionary, 
rather
than relying on the model's general training data, which is often outdated
or prone to hallucinating meanings for fast-evolving slang.

## The problem

Gen Z slang evolves quickly and is highly contextual, standard 
dictionaries
and general-purpose LLMs often can't keep up, and a plain LLM asked about 
a
term it wasn't trained on will frequently guess rather than admit it
doesn't know. This system is built for people who need a reliable read on
current slang: marketers tracking social media trends, educators and
researchers studying youth culture, or anyone encountering unfamiliar 
terms
in online communication.

RAG is the right approach here specifically because slang meaning is
dataset-specific and time-sensitive. Grounding responses in a curated,
current dictionary, rather than the model's static training data, is what
keeps answers accurate instead of confidently wrong.

## Data source

[MLBtrio/genz-slang-dataset](https://huggingface.co/datasets/MLBtrio/genz-slang-dataset)
on HuggingFace, loaded directly in the notebook. After cleaning (dropping
rows with missing slang terms or descriptions, removing duplicates), the
working dataset is 1,605 unique slang entries.

## Approach

1. **Data cleaning**: dropped rows missing a slang term or description,
   removed duplicate entries.
2. **Chunking strategy**: used unit-based (semantic) chunking rather than
   character-count chunking, each slang entry is wrapped in a labeled 
block
   (`TERM:`, `DEFINITION:`, `EXAMPLE:`, `CONTEXT:`, separated by `###`), 
so
   retrieval always pulls the full context for a term as one coherent
   block rather than a fragment.
3. **RAG pipeline**: built on OpenAI's Responses API with `file_search`.
   The system prompt forces the model to search the indexed file first and
   explicitly instructs it to say "I couldn't find that term" rather than
   guessing when a term isn't in the dataset.
4. **Evaluation**: ran 5 varied queries (factual lookup, 
usage/application,
   comparison, definition, sentiment/context analysis) through both the 
RAG
   system and a plain LLM baseline (same model, no retrieval), then scored
   both on two criteria: factual accuracy and hallucination rate.

## Results

The RAG system outperformed the plain LLM baseline on every test query.

| Query | System | Factual Accuracy (0-2) | Hallucination Rate (0-2) | 
Total (/4) |
|---|---|---|---|---|
| "Dank" | Baseline (LLM) | 1 | 0 | 1 |
| "Dank" | RAG System | 2 | 2 | 4 |
| "Rizz" | Baseline (LLM) | 2 | 0 | 2 |
| "Rizz" | RAG System | 2 | 2 | 4 |
| "Ate" vs "Left no crumbs" | Baseline (LLM) | 0 | 0 | 0 |
| "Ate" vs "Left no crumbs" | RAG System | 2 | 2 | 4 |

The baseline LLM's biggest failure mode wasn't getting definitions wrong,
it was confidently answering with plausible-sounding but incorrect or
outdated meanings, and never once declining to answer. The RAG system, by
contrast, either retrieved the correct grounded definition or correctly
stated it couldn't find the term, exactly the behavior the system prompt
was designed to enforce.

## Limitations

Symbol-heavy or phonetically-spelled slang (variants that don't exactly
match the indexed term) can create a retrieval gap where the vector search
misses a term that's technically in the dataset. A likely next step would
be normalizing symbol and phonetic variants before indexing, to make
retrieval more robust to how differently people actually type slang.

## Tech stack

Python, OpenAI Responses API (`file_search`), vector store-based 
retrieval.

## What's in this repo

| File | What it is |
|---|---|
| `RAG_Assignment (1).ipynb` | Full pipeline: data cleaning, chunking, RAG 
system, evaluation against baseline |
