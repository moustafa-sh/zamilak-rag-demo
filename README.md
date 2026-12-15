# Zamilak RAG Demo

A standalone portfolio demonstration adapted from Zamilak, an educational tutoring platform. It uses six original sample passages to show how an API retrieves lesson text, generates an answer, and returns the passages it cites. The demo has its own code and dataset.

## Run locally

Use Python 3.12. Run the commands from the project directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `DEMO_OPENROUTER_API_KEY` in `.env` using a key you created for this demo. Leave the other settings at their defaults for the first run. The live workflow sends the sample passages and your questions to OpenRouter. Indexing and answering can incur API charges. To run the tests, you can skip the key setup entirely.

```sh
python -m rag index
uvicorn app:create_app --factory --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API interactively.

```sh
curl http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the spring constant measured in the classroom experiment?","top_k":3}'
```

The health endpoint checks the local index. The ask endpoint accepts a question of 3–600 characters and an optional `top_k` of 1–5 (default 3). A successful response might look like this.

```json
{
  "status": "answered",
  "answer": "The spring constant was 50 N/m.",
  "sources": [
    {
      "id": "spring:measurements",
      "title": "The Spring Bench Experiment",
      "section": "Measuring a spring",
      "text": "At a classroom bench, a spring stretches by 2 cm under a force of 1 N and by 4 cm under 2 N. Within the range tested, the force is proportional to the extension. Using F = kx and converting 2 cm to 0.02 m gives k = 50 N/m."
    }
  ]
}
```

For a question outside the sample lessons, the pipeline can return `{"status":"insufficient_context","answer":null,"sources":[]}`. A missing index returns 503 on `/ask`, a provider failure or invalid generated answer returns 502, and invalid request fields return 422.

## How it works

```mermaid
flowchart LR
    A["Original lessons JSON"] --> B["Index command"]
    B --> C["OpenRouter embedding API"]
    C --> D[("Local ChromaDB")]
    B -->|"Section text and metadata"| D
    E["POST /ask"] --> F["Embed question"]
    F --> D
    D -->|"Nearest sections"| G["Filter by cosine distance"]
    G -->|"Evidence found"| H["OpenRouter chat API"]
    G -->|"No evidence found"| I["Abstain"]
    H --> J["Validate source IDs"]
    J --> K["Return answer and exact excerpts"]
```

1. **Indexing.** The CLI treats each lesson section as one chunk. It sends the text to the embedding model in one batch, then stores each returned vector in ChromaDB with the original text, stable ID, lesson title, and section label.
2. **Retrieval.** FastAPI receives a question. The same model embeds it, so the question and passages live in the same vector space. ChromaDB retrieves the nearest sections by cosine distance. The app discards hits beyond the configured cutoff and skips the chat model when nothing qualifies.
3. **Generation and attribution.** The chat model sees the question and the selected passages. It returns JSON with an answer and source IDs, or asks to abstain. The app checks each ID against the retrieved passages and attaches the original stored text.

### Technical decisions

- **Section-sized chunks** keep worked examples together and give each source a readable label. A bigger corpus would need evaluation of chunk sizes and overlap.
- **Explicit indexing** keeps the first API request predictable. The collection name is derived from the corpus bytes and embedding model, so a corpus edit or model change requires indexing again. An unchanged, complete index reuses stored vectors. Older collections remain on disk.
- **A local persistent store** keeps setup small and allows reuse after restart. The demo supplies its own vectors and runs ChromaDB with telemetry disabled. Embeddings represent semantic similarity. Cosine distance near zero indicates similar vector directions and gives no guarantee that a passage answers the question.
- **Source validation** ensures citations refer to passages actually shown to the model. An answer can still misinterpret a passage or cite one that does not support its claim.

The defaults use OpenRouter's [embedding API](https://openrouter.ai/docs/api_reference/embeddings) with `openai/text-embedding-3-small` and chat completions with `openai/gpt-4o-mini`. `DEMO_MAX_DISTANCE` controls the cutoff. Lower values are stricter. Changing the chat model leaves the stored embeddings usable.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests use actual FastAPI routing, the actual OpenAI SDK adapter, and temporary ChromaDB storage. An in-process HTTP mock supplies deterministic embeddings and model responses. No API key or paid request is needed.

## Scope

The six passages are synthetic. This demo has no authentication, upload endpoints, production deployment setup, or evaluation benchmark. Keep it on localhost. The cutoff is a starting point for experiments with real embeddings. The bundled test vectors check the implementation's behavior and cannot measure live retrieval or answer quality. The live provider path requires an API key.

For a file-by-file walkthrough and interview practice, see [INTERVIEW.md](INTERVIEW.md).
