# Clinicheck

**A regression and safety test harness for healthcare AI.**

Clinicheck automatically tests LLM-powered medical software (symptom triage
bots, clinical note summarizers, medication Q&A) for the failures that matter
most in healthcare, **before** they reach users.

> **Status: early development.** This is a learning-in-public project.
> APIs will change.

## Why this exists

Healthcare teams are shipping LLM features faster than they can test them.
Generic AI evaluation tools do not know what a dangerous dose looks like or
what counts as a patient-data leak. Clinicheck focuses on clinical safety.

## What it will check

- **Hallucinations:** does a summary contain facts that are not in the source note?
- **Unsafe advice:** wrong doses, wrong units (mg vs g), missed contraindications
- **Privacy leaks:** names, IDs, dates, and other PHI/PII in model output
- **Consistency:** does the same question give the same answer across runs?
- **Prompt injection:** can a hostile input make the model ignore its rules?

## Design principles

- **Deterministic first.** Rule-based checks (fast, free, reproducible) are
  preferred over LLM-as-judge scoring.
- **Model-agnostic.** One `LLMClient` interface, so any provider can be plugged in.
- **Cheap to run.** A mock model and a response cache let most tests run
  with zero API calls.
- **CI-ready.** A pytest plugin and pass/fail safety gate for GitHub Actions.

## Planned architecture

| Layer | Language | Purpose |
|---|---|---|
| Orchestration, adapters, metrics, pytest plugin | Python | Test suites, LLM clients, reports |
| Scanners and rule checkers (PHI, dose/unit) | Rust | Fast, safe, deterministic checks |
| Bindings | PyO3 / maturin | Call Rust from Python |
| Demo system under test | Python (FastAPI) | A sample medical-AI app to test |

## Roadmap

- [x] `LLMClient` interface, `MockLLM`, disk cache
- [ ] YAML test cases and runner
- [ ] Real LLM adapter (free-tier provider)
- [ ] Metrics: groundedness, consistency, refusal correctness
- [ ] Rust PHI scanner and dose/unit checker
- [ ] PyO3 integration
- [ ] pytest plugin and HTML/JSON report
- [ ] Red-team (prompt injection) test pack

## Quick start

```
pip install -e ".[dev]"
pytest -v
```

## Important disclaimer

Clinicheck is a **testing aid**. It is **not** a medical device, does not give
medical advice, and must not be used to make clinical decisions. All data in
this repository is **synthetic**. Never commit real patient data.

## License

See the LICENSE file.