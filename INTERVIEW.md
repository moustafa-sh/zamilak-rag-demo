# Interview walkthrough

## A 30-second explanation

“I made a standalone RAG demo based on a retrieval pattern I used in Zamilak. An indexing command turns a small set of original lessons into embeddings and stores them in ChromaDB. When someone asks a question, the API retrieves matching passages and sends them to an answer model. The model returns source IDs, and the API checks those IDs before attaching the original passages. I tested that pipeline with a real local vector store and simulated provider responses.”

## Files and responsibilities

| File | What to know |
| --- | --- |
| `app.py` | The API boundary. `AskRequest` validates input, `Source` and `Answer` describe the response, and `create_app()` wires the components together. `health()` checks the index, and `ask()` translates expected failures into HTTP responses. |
| `rag.py` | The retrieval and generation workflow. `Settings.from_env()` loads demo configuration and `make_provider()` prepares the API adapter. `LessonIndex.__init__()` turns sections into chunks and chooses a collection. `ready_collection()` checks for a complete index, `build()` embeds and stores chunks, and `retrieve()` searches and filters them. `answer_question()` calls the generator if evidence exists, validates IDs, and assembles the response. `main()` runs the indexing CLI. |
| `provider.py` | The external API boundary. `OpenRouter.embed()` requests vectors and restores the input order using the returned indices. `OpenRouter.generate()` packages the question and passages, requests JSON, and parses the response. `ProviderError` lets the rest of the app handle those failures without returning provider details. |
| `data/lessons.json` | Original fixture lessons. Each section becomes a chunk with a stable ID, a title, a section label, and the text returned in citations. |
| `tests/test_demo.py` | `setUp()` opens a temporary store and installs a mock HTTP transport. `handle_request()` simulates both provider endpoints, and `vector()` gives predictable results for the small corpus. The test cases verify indexing, answers, errors, and abstentions. |
| `requirements.txt` | Pinned direct dependencies used for the application, server, and tests. |
| `.env.example` and `.gitignore` | The example names settings and leaves the credential empty. The ignore rules cover local credentials, the environment, the generated database, and other local artifacts. |
| `README.md` and `INTERVIEW.md` | Setup and architecture, plus this guide for explaining the implementation. |

## Trace one request

Ask “What spring constant did the class measure?” The request validator trims the input and checks the length. `retrieve()` embeds it, looks up nearby vectors, and returns passed-threshold sections. A weak match can stop the request here. Otherwise the answer model receives those sections and may cite `spring:measurements`. The app looks up that exact ID in the retrieved records and returns its text, which shows the calculation \(1\text{ N} / 0.02\text{ m} = 50\text{ N/m}\).

## Questions to practise

1. **What makes this RAG?** It retrieves external lesson passages at question time and adds them to the model request. Model weights stay the same.
2. **Why use embeddings for both the text and the question?** They place both in the same vector space, where comparing directions can surface related wording. Try explaining a vocabulary mismatch, such as “stretch” and “extension.”
3. **What does cosine distance measure?** The difference in vector direction. A low distance suggests semantic similarity. To choose a cutoff, label a set of relevant and irrelevant question–passage pairs, then measure the effect on recall and false matches.
4. **Why index ahead of time?** Document vectors can be computed once. A request needs a question vector and a retrieval query. A changed embedding model can produce different coordinates or dimensions, which is why the app asks for a new index.
5. **What do citations guarantee?** The cited ID is from the supplied context and the returned excerpt is the stored text. Whether the excerpt actually supports the claim still requires evaluation.
6. **How would you debug a wrong answer?** Inspect the retrieved passages first. If the right section is absent, examine chunking, embedding matches, and retrieval settings. If the right section is present, inspect the generation and citation behavior.
7. **Which parts of the tests are real?** FastAPI request validation, SDK request construction, ChromaDB queries, and citation validation. The HTTP responses provide simulated vectors and generated text, so the tests establish behavior with known inputs.
8. **What would you improve after this demo?** Start with a labeled retrieval and answer evaluation set. Use its results to decide whether chunk overlap, keyword retrieval, or reranking would solve observed problems.

Try answering questions 1, 5, and 7 aloud without the guide. Then trace a question that gets no matching lesson and explain which API request the app avoids.
