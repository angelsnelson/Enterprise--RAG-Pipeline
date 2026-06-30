# Enterprise AI Knowledge API (RAG Pipeline)

This project implements a Retrieval-Augmented Generation (RAG) pipeline exposing a FastAPI web server. It allows ingestion of PDF documents located in the `./docs/` folder, processes and indexes them into a local Chroma vector database, and allows querying those documents using either OpenAI (GPT-4o-mini) or a fully local LLM running via Ollama (e.g., Llama 3).

---

## Key Features
*   **Dual LLM Provider Support:** Easily toggle between OpenAI and a 100% local stack using Ollama via environment variables.
*   **Automated Document Splitting & Indexing:** Seamless chunking (1000 characters with 200 overlap) and database storage.
*   **Model-Specific Vector Databases:** Avoids embedding dimension mismatches by separating database storage folders based on the embedding model name (e.g., `chroma_db_openai_text-embedding-3-small` vs `chroma_db_ollama_nomic-embed-text`).
*   **Strict Enterprise Guardrails:** Instructs the LLM to only answer queries based on the provided document context, otherwise responding with a strict fallback statement: *"I cannot find the answer in the provided documents."*

---

## Project Structure
*   `main.py`: The FastAPI application exposing routes for ingestion and querying.
*   `rag_engine.py`: The core RAG logic implementing document ingestion, vector retrieval, and LLM orchestration.
*   `docs/`: Folder where your PDF files should be placed before running ingestion.
*   `requirements.txt`: Python package dependencies.
*   `.env.example`: Configuration template for API keys and model parameters.

---

## Local Setup Guide

Follow these steps to set up the project locally on macOS:

### 1. Clone the repository and navigate to the project directory
```bash
cd Enterprise--RAG-Pipeline
```

### 2. Set up a Python Virtual Environment
A virtual environment (`venv`) has already been initialized in the workspace. If you need to re-create it:
```bash
python3 -m venv venv
```

Activate the virtual environment:
```bash
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries from the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the template configuration file to create your active environment file:
```bash
cp .env.example .env
```
Open `.env` and fill in the values depending on whether you want to use OpenAI or local Ollama (see instructions below).

---

## Setting up Ollama for Local Execution (No API Restrictions)

Using Ollama allows you to run LLMs and Embeddings locally on your machine for free, offline, and without any API rate limits or restrictions.

### 1. Install Ollama
*   Go to [Ollama's Official Website](https://ollama.com/) and download the application for macOS.
*   Install and launch the Ollama application. You should see the Ollama icon in your macOS menu bar.

### 2. Pull the LLM and Embedding Models
Open a new terminal window and download the required models:

```bash
# 1. Pull the chat LLM (e.g., Llama 3)
ollama pull llama3

# 2. Pull the Embedding Model (recommended high-quality local embedding)
ollama pull nomic-embed-text
```

### 3. Update the `.env` Configuration
Configure the application to use Ollama by updating your `.env` file to match the following configuration:

```env
# Choose your LLM Provider: "ollama"
LLM_PROVIDER=ollama

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=llama3
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

When `LLM_PROVIDER` is set to `ollama`, the backend will connect to your local Ollama server, use `nomic-embed-text` to encode text chunks, save them to a local folder named `chroma_db_ollama_nomic-embed-text`, and answer your questions using `llama3`.

---

## Running the Application

Ensure your virtual environment is active, and start the development server using Uvicorn:

```bash
uvicorn main:app --reload
```

The API will now be running at `http://127.0.0.1:8000`. You can access the interactive API docs at `http://127.0.0.1:8000/docs`.

---

## Using the API

The application provides two core endpoints. Here is how you can use them:

### 1. Ingest Documents
Place the PDF documents you want to query inside the `./docs/` folder (e.g., `docs/resume_angel_s_nelson_.pdf` is already included). Then, trigger the ingestion endpoint to process the files and save them to the vector store:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest
```

**Successful Response:**
```json
{
  "status": "success",
  "message": "Process finished: Successfully indexed 5 text chunks."
}
```

### 2. Query the Knowledge Base
After documents are ingested, you can ask questions about their content. The API will search for matching context chunks and use the LLM to generate an answer:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
     -H "Content-Type: application/json" \
     -d '{"question": "What is Angel Nelson'\''s professional experience?"}'
```

**Successful Response:**
```json
{
  "query": "What is Angel Nelson's professional experience?",
  "answer": "Based on the provided documents, Angel S. Nelson is a Software Engineer with experience..."
}
```

---

## Tunneling with Cloudflare Tunnel (`cloudflared`)

You can easily share this local API and Web GUI over the internet (without port forwarding or exposing your IP address) using a Cloudflare Tunnel.

### Prerequisites
Install the `cloudflared` CLI utility on your machine:
```bash
brew install cloudflared
```

### Option 1: Quick Tunnel (No Account Required)
This generates a temporary, random public URL (e.g., `https://random-subdomain.trycloudflare.com`) routing to your local app:
```bash
cloudflared tunnel --url http://localhost:8000
```
Open the generated `.trycloudflare.com` link in your browser to access the Web GUI or call the API remotely.

### Option 2: Named/Persistent Tunnel (Cloudflare Account & Custom Domain Required)
If you have a domain managed by Cloudflare, you can route a permanent subdomain to it:

1. **Login to Cloudflare:**
   ```bash
   cloudflared tunnel login
   ```
2. **Create the Tunnel:**
   ```bash
   cloudflared tunnel create enterprise-rag
   ```
3. **Configure DNS Routing:**
   ```bash
   cloudflared tunnel route dns enterprise-rag yourdomain.com
   ```
4. **Run the Tunnel:**
   ```bash
   cloudflared tunnel run --url http://localhost:8000 enterprise-rag
   ```