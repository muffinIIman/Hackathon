# Privacy and offline operation

## Does payment data leave this laptop?

Payment data does not leave this laptop. The sidebar card says "Running offline", "All scoring local", and "0 network calls". The footer says the console runs offline. Scoring reads the saved model, the saved thresholds, the saved rules, and the local CSV. The decision log is the SQLite file `data/app.db` on this machine. Dispositions typed by an analyst are written to that same file.

The dataset datasheet states that no real personal data is used. Payer and merchant ids are opaque synthetic strings. No API keys or credentials are stored in the generator. Metrics are illustrative and any public mention is supposed to carry a simulated label.

The QR HMAC key is created locally in `data/qr_secret.key` and is listed in `.gitignore`. It is not part of the payment history.

Retrieval for the knowledge notes, when the local embedder is used, talks only to Ollama at `http://127.0.0.1:11434` with the model `nomic-embed-text`. The assistant chat model on that same address is `qwen2.5:3b`. If that process is not reachable, retrieval uses a keyword score computed in this process over `data/chunks.json`, and the assistant shows the two closest notes instead of a generated answer. No other host is used. The knowledge notes themselves are the Markdown files under `knowledge/`, copied from the project files, not from a remote store.

`tests/test_offline.py` checks `app/`, `src/`, and `knowledge/` for URLs. A URL is allowed only when the host is localhost or 127.0.0.1. Any other host fails that test. Imports of requests, urllib, httpx, openai, and anthropic in `app/` and `src/` also fail it.

## Version française

Les données de paiement ne quittent pas cet ordinateur. Le score, le journal et la clé QR restent dans des fichiers locaux. Le seul service d'embeddings autorisé est Ollama sur `http://127.0.0.1:11434`. S'il ne répond pas, la recherche se fait par mots-clés dans ce processus. Aucune autre adresse réseau n'est utilisée.
