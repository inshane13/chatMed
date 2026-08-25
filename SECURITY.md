# Security Policy

## Supported versions

This project is in active development on `main`; only the latest revision is
supported. Pull the latest changes before reporting an issue.

## Reporting a vulnerability

**Do not open a public issue for security reports.**

Contact: open a GitHub advisory draft (Security → Advisories → New draft) or
reach the maintainer directly; you will get an acknowledgment within 7 days.
Please include reproduction steps, affected components, and any logs/trace IDs
that help correlate.

## Scope and design notes

- **Secrets** live only in `.env` / environment variables and are gitignored.
  Never commit credentials; CI runs without them.
- **Auth**: Google OAuth activates automatically when configured; sessions are
  otherwise anonymous but strictly isolated per session ID.
- **Authorization**: retrieval results are owner-scoped (ACL filters at the
  Qdrant layer); explicit document shares are revocable and take effect on
  the next query.
- **Untrusted content**: everything extracted from PDFs is treated as
  untrusted data (`<document_context>` rule in prompts); uploads are
  type-checked (`application/pdf`).
- **CSRF**: cross-site non-navigation requests are rejected by middleware
  (Fetch-Metadata headers).
- **PHI redaction**: optional regex/presidio scrubbing at ingestion time
  (`phi` extra + `PHI_REDACTION=true`).
- **Data at rest**: SQLite store and retained uploads live under `data/`
  (gitignored). Qdrant volumes persist inside Docker volumes.

## Known limitations

- Local-first deployment: TLS termination, rate limiting, and audit logging
  are the deployer's responsibility when exposing the app beyond localhost.
- The medical-safety heuristics (dosage caution, emergency gate, abstention)
  are best-effort guardrails, not certified safety mechanisms.
