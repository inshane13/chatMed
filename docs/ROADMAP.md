# chatMed Product & Technical Roadmap

Status: living document · Owner: @inshane13 · Last updated: 2026-08-25

## Vision

> Bring your own medical knowledge. Get a private, citation-backed AI study
> system in your browser — built for medical students and exam aspirants
> (NEET-PG / INI-CET first, USMLE later).

Positioning: **not** "ChatGPT for PDFs" (generic doc-chat exists). The product
turns a student's own textbooks, notes, and PDFs into an interactive study
environment — ask, summarize, extract, compare, quiz, flashcards — always
traceable to book + page.

## Decision record (2026-08 planning session)

| Domain | Decision |
|---|---|
| Users | Medical students + exam aspirants; MBBS 1st–3rd yr beachhead |
| Devices | Phones/tablets primary (incl. mid-range Android tabs); laptops secondary |
| Business | Freemium SaaS. Free tier must cost ~₹0 to serve; premium sells convenience (sync, hosted models, no-key friction). Institutions/B2B later |
| Launch sequencing | **$0-infra first**: installable PWA, client-side processing, BYO free LLM key. Servers/billing only after traction |
| Cloud stack | Next.js PWA (new private repo), deployable on Vercel free tier |
| Book privacy | Books parsed/indexed **on-device**, never stored centrally; only retrieved snippets transit to the LLM API per question |
| PHI (patient reports) | Per-upload consent flow + optional on-device redaction (port presidio logic) + delete-my-data |
| Two editions | `chatmed` repo = Local/open edition (laptops, dev lab). New private repo = Cloud/PWA edition |
| Killer feature | Quiz-from-my-books + **Anki .apkg export** |

## Why hybrid (and not everything-on-our-servers)

Hosting inference for thousands of students = AI-SaaS burn rate with no moat
(ChatGPT/NotebookLM/AnythingLLM all exist). The defensible layer is the
medical-study workflow on the student's own knowledge, with citations.
Free-tier compute therefore lives on the student's device; paid tiers sell
what genuinely needs servers.

Free-tier quality note: BYO Groq keys give students Llama-3.3-70B / GPT-OSS-
120B free (30 RPM / 14.4k req-day) — *better* than typical local 14B setups,
at zero cost to us.

## chatMed Cloud architecture (v0.1)

```
iPad / Samsung tab / phone — installable PWA
  ├─ pdf.js                parse books locally
  ├─ transformers.js       embeddings (MiniLM; WASM default, WebGPU when present)
  ├─ IndexedDB + Orama     vector + keyword hybrid index (per-book and cross-book)
  ├─ Retrieval             top-k chunks; leave device only as prompt context
  ├─ Generation            BYO key: Groq primary · Gemini fallback (OpenAI-compatible)
  └─ Study tools           quiz sessions · Anki .apkg export · chapter scoping via PDF TOC

Server (revenue-gated, C3): auth · sync · billing · hosted-model premium tier
```

## Milestones

### C0 — Core loop (target 2–3 wk)
Next.js PWA scaffold · pdf.js ingest pipeline · embeddings+index · chat with
page-level citations (`[Book, p. X]`) · settings screen with guided BYO-key
flow (Groq → Gemini).

**Accept:** upload a ~500-page PDF on a mid-range Android tablet; ask a
question; receive a cited answer within ~15 s of index completion.

### C1 — Study features (2–3 wk)
Library page (books list, delete/re-index) · quiz-from-my-books task ·
**Anki .apkg export** · chapter scoping from bookmarks/TOC.

**Accept:** generate 20 MCQs from a chapter; exported deck imports into Anki.

### C2 — Retention (2 wk)
Chat history (IndexedDB) · progress per book/topic · PWA polish: offline app
shell, icons, splash, Add-to-Home-Screen on iPad Safari + Android Chrome.

**Accept:** installed-PWA experience feels native; history survives restarts.

### C3 — Business gate (only after ≥50 weekly-active pilot users)
Email/Google auth · server-side library metadata + history sync · Razorpay
(₹299/mo India) + Stripe ($12/mo global) · hosted-model premium tier ·
delete-my-data endpoint.

## Risk register

| Risk | Mitigation |
|---|---|
| IndexedDB size caps for huge textbooks | Embedding quantization (Int8), chunk dedup, lazy re-index from cached file handle |
| Safari/iOS WebGPU gaps or quota errors | WASM path default-on; WebGPU strictly progressive enhancement |
| BYO-key friction hurts conversion | Guided one-time key flow with screenshots; post-C3 optional trial mode on app key, rate-limited |
| Textbook copyright optics | On-device processing, zero central corpus, explicit ToS language; legal review before C3 |
| Patient-report privacy / DPDP Act | Consent-per-upload, redaction option, India hosting region when C3 lands |
| Free provider roster churn (models pulled) | Multi-provider adapter (Groq/Gemini/OpenRouter-compatible); provider abstraction from day one |

## Pricing hypotheses (validate at C3, not before)

₹199/mo student · ₹499/semester · $12–20/mo international. Institution
(college-wide curriculum assistant) explored after consumer traction.

## Relationship to this repo (chatMed Local)

This repo remains the open-source local edition: laptop users, full privacy,
Ollama-powered. It doubles as the R&D lab — prompts, retrieval tuning, and
eval harnesses here get ported to TypeScript in the cloud edition. Shared
artifacts to port: `rag/prompts.py` (task prompts incl. quiz), citation
validation logic, abstention gate, eval golden sets.
