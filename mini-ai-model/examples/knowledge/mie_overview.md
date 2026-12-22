# MIE Knowledge Base Overview

## What MIE Is
MIE (Mini Intelligence Engine) is a modular, locally executable AI engine written in Python. It runs open-weight language models on the user's own machine and keeps conversations, memory, and documents local.

## Model Storage and Runtime
By default, downloaded model files are stored in %LOCALAPPDATA%\MIE\models. The directory can be changed with the MIE_MODEL_DIR environment variable. Models are executed through llama.cpp using GGUF files; CPU execution works everywhere and NVIDIA GPUs are used when a compatible CUDA build is available.

## Knowledge and Retrieval
Documents are split into overlapping chunks of about 300 estimated tokens. Each chunk is embedded with a local embedding model and stored in a SQLite vector index with an FTS5 lexical index. Retrieval combines vector similarity with BM25 lexical ranking.

## Privacy
Every knowledge document and chunk is scoped to an owner_id. Retrieval for one owner never considers documents belonging to another owner.
