# Submission checklist

- [ ] Choose a jurisdiction and obtain public legislation and official guidance.
- [ ] Record official URLs, document versions and retrieval dates.
- [ ] Upload the documents and test ingestion and citations.
- [ ] Run at least 15 reviewed questions, including unanswerable questions.
- [ ] Review answer correctness and whether each cited passage supports the claim.
- [ ] Capture screenshots of model loading, processing, chat and PDF export.
- [ ] Do not commit API keys, private documents or the local chat database.

## Evaluation limitations
The included fictional fixture tests expected answerability behavior, not legal accuracy. The runner does not measure citation entailment or recall against gold passages. For a final evaluation, annotate expected source sections and answer facts, then report retrieval recall, groundedness and abstention accuracy.

## Deployment
Run locally for the single-user demo. A shared deployment needs authentication, per-user data isolation, secure secret management, rate limiting, retention controls and a production database. Never expose the included shared SQLite history to untrusted users.
