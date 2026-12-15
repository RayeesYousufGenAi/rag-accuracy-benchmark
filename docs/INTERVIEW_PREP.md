# Interview Preparation — `rag-accuracy-benchmark`

- **Category:** RAG and Knowledge Systems
- **Target Role:** RAG & Groundedness Engineer
- **Architecture:** Information retrieval Recall@k, MRR, and NDCG@k metrics.
- **Key Design Decision:** Computing log-discounted ideal DCG capped at min(k, |relevant|).
- **Testing & Quality:** Automated unit/integration tests run offline without paid API keys (`1/1` passing).
- **Limitations:** Baseline deterministic heuristics are designed for reproducible benchmarking and should be paired with human expert review in production.
- **Common Interview Question:** *How would you extend `rag-accuracy-benchmark` for production scale?* Add persistent storage (PostgreSQL), async worker queues, configurable rubric weights, and human-in-the-loop audit logs.
