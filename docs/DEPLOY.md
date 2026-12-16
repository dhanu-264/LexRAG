# Deployment notes

Not yet tested on a live host. Hosting free tiers and settings change, so check the host's current docs.

Before deploying:
1. Run `pip freeze > requirements.lock` after a clean install and commit it. The Dockerfile uses it when present.
2. Build the index locally and keep `data/processed/chunks.jsonl`. Do not re-embed on every start.
3. Run `docker compose up` on a clean machine and ask one question (the cold-start test).

Choices that depend on the host:
- Qdrant: Qdrant Cloud's free tier (set `QDRANT_URL` and `QDRANT_API_KEY`), or a Qdrant container next to the API.
- Memory: if bge-base and the reranker do not fit, switch to bge-small and record it in the README.
- Secrets: set `ANTHROPIC_API_KEY` in the host's secret settings, never in the image.
- Only the API and the UI need public ports. Set `api.cors_origin` to the UI's address.

After deploying, ask 5 sample questions on the live URL and check each answer has citations. Check the URL weekly in case a free tier sleeps.
