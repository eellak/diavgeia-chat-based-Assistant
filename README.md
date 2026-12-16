# Diavgeia Chat-Based Assistant

A Greek-language RAG assistant for **Διαύγεια** (Diavgeia) government documents.
Ask natural-language questions; the assistant retrieves relevant decisions from
Elasticsearch and answers with **Google Gemini (Vertex AI)**, citing the ΑΔΑ
number of each document it used.

This repo is the cleaned starting point for an **EELLAK-supported** extension of
the original prototype. The underlying corpus, extraction pipeline, boilerplate
analysis, and RAG benchmark are described in our paper — see [Research](#research).

## Demo

*DiavgeiaAssistant* answers questions over real Διαύγεια decisions (indexed with a
Greek analyzer + structured metadata), using **Gemini (Vertex AI)**. Run it locally
with the steps in [Running](#running). It includes:

- **Grounded answers with clickable citations** — every cited ΑΔΑ links to the
  official decision on `diavgeia.gov.gr`, and the assistant **declines when the
  evidence isn't there** instead of hallucinating.
- **Exact structured answers** for quantitative questions — *"how many decisions
  did organisation X issue / of type Y / in period Z?"* are computed by a database
  **aggregation over the metadata**, not guessed by the model.
- **Multi-field retrieval** (decision text + boosted title) for *"find / what does
  it say?"* questions.

**Try asking (in Greek):**

```
πόσες αποφάσεις εξέδωσε ο ΕΚΕΤΑ;        →  exact count, organisation name resolved
τι λέει η απόφαση για το Ωδείο Πάρου;    →  grounded answer with clickable ΑΔΑ links
ποια είναι η πρωτεύουσα της Γαλλίας;      →  politely declines (grounded refusal)
```

![Demo recording](docs/demo.gif)

*The recording predates these upgrades and shows an earlier interface.*

---

## Repo layout

```
.
├── streamlit_ui/
│   ├── streamlit_app_v2.py       Streamlit chat UI — current interface (entry point)
│   └── assets/                   Bot/user avatars
│
├── diaygeia/                     Assistant Python package
│   ├── bot/response.py           DiaygeiaBot — retrieval + Gemini generation
│   ├── domain.py                 Conversation dataclass / DataFrame wrapper
│   ├── session/manage_session.py Redis-backed per-user chat history
│   ├── data_io/redis/engine.py   Redis connection factory
│   ├── txt_to_index.py           Bulk-index local .txt files into Elasticsearch
│   ├── index_diavgeia_dataset.py Stream the public glossAPI/diavgeia dataset into ES
│   ├── aggregation/              Structured metadata queries + Diavgeia OpenData name lookups
│   └── grounding.py              Source links, ΑΔΑ citations, insufficient-evidence reply
│
├── Diaygeia.ipynb                Data-processing notebook
├── Dockerfile                    Image used by docker-compose
├── docker-compose.yml            redis + elasticsearch + kibana + streamlit (auth on, localhost-only)
├── docker/es-setup.sh            One-shot setup: Kibana's password + the app and loader Elasticsearch users
├── .env.example                  Template for the service passwords (copy to .env)
├── .dockerignore                 Allow-list of the files that go into the Docker image
├── requirements.txt              Python deps
└── .gitignore
```

A `secrets/gcp-sa.json` file (gitignored) must hold your GCP service-account
key — `docker-compose.yml` mounts it read-only into the container. A `.env` file
(gitignored, created from `.env.example`) holds the Elasticsearch and Redis passwords.

---

## How it works

1. User asks a question in the Streamlit UI.
2. **Structured path first** (`DiaygeiaBot.try_structured`): if the question is
   *countable* ("how many / by type / by org / in period Z") it is answered by an
   exact Elasticsearch **aggregation** over the metadata — not by the LLM — and
   returned immediately (see [Structured queries](#structured-queries-counts--aggregations)).
   Otherwise it falls through to retrieval:
3. `DiaygeiaBot.get_context_multi` runs a multi-field BM25 query — over the decision
   text and its **boosted `subject`** (the high-signal title) — against the
   `diaygeia` index and pulls the top-k matching decisions. (The single-field
   `get_context` is kept as a baseline.)
4. Recent conversation history is fetched from Redis (compressed JSON keyed by
   `session_id`).
5. The retrieved context, history, and user question are sent to **Gemini
   (Vertex AI)**, instructed to answer **only from that context** (or say it doesn't
   have enough information) and to cite the ΑΔΑ of each decision it used — those ΑΔΑs
   become clickable links to diavgeia.gov.gr (see [Grounding & citations](#grounding--citations)).
6. The new turn is appended to Redis history.

---

## Structured queries (counts & aggregations)

RAG is great at *"what does a decision say"* but weak at *"how many"* — the LLM only
sees the top-k snippets and can't count across the corpus. So **countable questions
are routed to Elasticsearch instead of the LLM**:

- `diaygeia/aggregation/structured_query.py` — `build_spec` (Gemini, temperature 0)
  turns a Greek question into a query spec, run as an ES **`count`** or **`terms`
  (group-by)** with filters on decision type, organisation, thematic category and
  **issue-date range**. Non-countable questions return `None` → RAG.
- `diaygeia/aggregation/diavgeia_lookup.py` — resolves the opaque metadata IDs to
  human names via the public **Diavgeia OpenData API** (`/opendata/types`,
  `/opendata/organizations/{id}`), cached on disk, so answers read *"98 αποφάσεις του
  ΕΚΕΤΑ"* and a user can filter by an organisation's name.

Examples that now get exact, grounded answers:

```
πόσες αποφάσεις εξέδωσε το ΕΚΕΤΑ;             → 98
ποια είναι η κατανομή των αποφάσεων ανά τύπο;  → Γ.3.2: 1.544 · Ε.4: 456
πόσες αποφάσεις τον Σεπτέμβριο 2025;           → 432
```

**Name resolution needs a warm cache.** After indexing, resolve the organisation ids
present in your index once (idempotent; cached to a gitignored `.diavgeia_cache/`),
with `ES_APP_PASSWORD` exported from your `.env` (the app's read-only user is enough):

```python
import os
from elasticsearch import Elasticsearch
from diaygeia.aggregation import diavgeia_lookup as lk
es = Elasticsearch("http://localhost:9200", basic_auth=("diaygeia_app", os.environ["ES_APP_PASSWORD"]))
lk.warm_org_cache(es, "diaygeia")
```

The cache is copied into the UI image when it's built, so rebuild the image afterwards:
`docker compose up -d --build streamlit`.

Only counting/filtering is supported — the dataset metadata has no monetary amounts,
so "total spent" sums are out of scope.

---

## Grounding & citations

To keep answers trustworthy, the RAG path (`diaygeia/grounding.py`) adds three things:

- **Clickable sources** — every ΑΔΑ the model cites becomes a link to the official
  decision (`https://diavgeia.gov.gr/doc/{ada}`), but **only for ΑΔΑs that were
  actually retrieved** — a hallucinated id is never linked.
- **"I don't know" instead of guessing** — the generation prompt tells Gemini to
  answer *only* from the retrieved context and otherwise say it lacks the
  information; if retrieval returns nothing, a fixed insufficient-evidence reply is
  used and the LLM isn't called at all.
- **Evidence panel** — toggle "Εμφάνιση context (πηγών)" in the sidebar to see the
  exact decisions behind each answer (ΑΔΑ links + snippets).

---

## Evaluation

The upgrades were measured **head-to-head against the original prototype on the same
index** — only the *system* changes (retrieval field, generation prompt, structured
routing), never the data or the model (`gemini-2.5-flash` for both), so any difference is
attributable to the upgrades. Ground truth for the count questions comes straight from
Elasticsearch; refusals are checked against a fixed off-topic set; the retrieval set is 50
auto-generated natural-language questions, each paraphrasing a decision's title with that
decision as the gold answer.

On a **50,000-document** index:

| Metric | Old (prototype) | New (upgraded) |
|---|---|---|
| Retrieval recall@5 | 46% | **66%** |
| Retrieval MRR | 0.37 | **0.59** |
| Quantitative exact-match | 0% | **92%** |
| Refusal on off-topic questions | 0% | **88%** |

- **Quantitative** is the headline: the prototype cannot count across the corpus (0 of 13
  count questions correct); the structured path answers exactly (12 of 13) — the concrete
  fix for the quantitative weakness.
- **Retrieval**: boosting the high-signal title (`subject`) field recovers about one in
  five more correct documents in the top-5, and ranks them higher.
- **Grounding**: the prototype answered every off-topic question from its own knowledge
  (0 refusals); the new system declines 7 of 8.

*(The evaluation harness itself is kept out of the repo — this section reports its
results.)*

---

## Optional: cross-encoder reranking (Tier 1)

Retrieval is multi-field BM25 by default. For higher precision on vague or
paraphrased questions, you can optionally re-rank the top BM25 candidates with a
multilingual **cross-encoder**:

```bash
export USE_RERANK=1                             # off by default
export RERANKER_MODEL=BAAI/bge-reranker-v2-m3   # Greek-capable (default)
pip install sentence-transformers               # extra dep, kept out of the base image
```

`get_context_multi` then over-fetches a pool of BM25 hits and re-orders them with
the cross-encoder, keeping the true top-k. It is **heavy** (a large model plus
RAM/GPU) and intended for a resourced host — **not** the default laptop container;
if the model cannot load, retrieval falls back to plain BM25 order. In our testing
`bge-reranker-v2-m3` handled Greek well, while smaller/base rerankers hurt results.

---

## Running

### 1. Drop your GCP service-account JSON into `secrets/`

```bash
mkdir -p secrets
cp /path/to/your-service-account.json secrets/gcp-sa.json
```

`docker-compose.yml` mounts this at `/app/secrets/gcp-sa.json` inside the
container. The GCP project ID and Gemini model are already set in the compose
file — edit them there if you need different values.

### 2. Set the service passwords in `.env`

Elasticsearch and Redis run with authentication. Create your `.env` from the
template and fill in strong random values (compose refuses to start without them):

```bash
cp .env.example .env
openssl rand -hex 24      # run five times: one value for each password in .env
```

### 3. Build and start the stack

```bash
docker compose up --build
```

This brings up Redis 8.10, Elasticsearch 9.5 and Kibana 9.5, and the Streamlit UI.
UI → http://localhost:8501 · Kibana → http://localhost:5601 (log in as `elastic`).
Every port is bound to `127.0.0.1`, and Redis is not published on the host at all.

First, a one-shot `setup` step ([`docker/es-setup.sh`](docker/es-setup.sh)) gives Kibana its
own `kibana_system` password and creates two Elasticsearch users with only the rights they
need: `diaygeia_app`, which the UI uses and which can only read the `diaygeia` index, and
`diaygeia_loader`, which the indexing scripts in step 4 use and which can only create and
fill that index.

The app connects to Elasticsearch and Redis only at the hosts set in `ELASTICSEARCH_HOST` and
`REDIS_HOST` (docker-compose sets `elasticsearch` and `redis`; outside Docker both default to
`localhost`). If either can't be reached, the app stops with an error naming the host and the
settings to check.

> **Upgrading from an earlier version?** Add `ES_APP_PASSWORD` and `ES_LOADER_PASSWORD` to
> your `.env` (see `.env.example`), then run `docker compose up -d --build`: the setup step
> creates the two users on your existing Elasticsearch, and your index is kept.

> **Upgrading from a version older than October 2026?** Those versions kept each chat in
> Redis under its bare session id, with no expiry, and the current app never reads or
> removes those keys. After `docker compose up -d --build`, count them, then delete them:
>
> ```bash
> docker compose exec streamlit python -m diaygeia.session.cleanup_old_chats
> docker compose exec streamlit python -m diaygeia.session.cleanup_old_chats --delete
> ```
>
> A key is deleted only if its value is one of this app's old chats, so keys of other
> applications in the same Redis are left alone.

> **Upgrading from the earlier Elasticsearch 7.11 setup?** Elasticsearch 9 cannot open 7.x
> data, so the stack now uses a new data volume (`elasticsearch9-data`) and the index must be
> rebuilt once with step 4 below. The old volume is left untouched; delete it when you no
> longer need it (`docker volume ls`, then `docker volume rm <project>_elasticsearch-data`).

### 4. Populate Elasticsearch

The bot has nothing to retrieve until the `diaygeia` index is filled. Two ways:

**Option A — load the public Diavgeia dataset (recommended).**
Stream documents directly from the open
[`glossAPI/diavgeia`](https://huggingface.co/datasets/glossAPI/diavgeia) dataset
(CC BY 4.0) — no local files needed. The dataset is *gated* (auto-approval): open
the page once and accept the terms, then authenticate with a Hugging Face token.
With the stack running (Elasticsearch on `localhost:9200`, password-protected):

```bash
set -a; source .env; set +a          # load the passwords from .env into this shell
export ELASTICSEARCH_USER=diaygeia_loader ELASTICSEARCH_PASSWORD="$ES_LOADER_PASSWORD"   # log in as the loader user
pip install datasets                 # already in requirements.txt / the image — needed only when running on the host
huggingface-cli login                # or: export HF_TOKEN=hf_xxx

# stream + bulk-index the first N documents (start small, grow later)
python diaygeia/index_diavgeia_dataset.py --limit 2000 --recreate
python diaygeia/index_diavgeia_dataset.py --limit 50000
```

The loader indexes each decision's Markdown text (with a Greek analyzer) plus
structured metadata — ΑΔΑ, organisation, decision type, dates, thematic
categories. Use `--es <url>` (or `ELASTICSEARCH_URL`) to target a different
Elasticsearch, and `--help` for all options.

> **Indexing stopped with exit code 137?** That means it ran out of memory — Elasticsearch,
> Kibana, the UI and the loader share Docker's memory, and ~4 GB is tight. Give Docker more
> memory (Docker Desktop → Settings → Resources), or pause Kibana during the load with
> `docker compose stop kibana` and bring it back afterwards with `docker compose start kibana`.

**Option B — index your own `.txt` files.**
Mount a folder of `.txt` decisions into the running container and run the
original indexer as the loader user (adjust the hardcoded `path` at the top of the script first):

```bash
set -a; source .env; set +a
ELASTICSEARCH_PASSWORD="$ES_LOADER_PASSWORD" docker compose exec -e ELASTICSEARCH_USER=diaygeia_loader -e ELASTICSEARCH_PASSWORD streamlit python diaygeia/txt_to_index.py
```

---

## Security

- **Authentication on.** Elasticsearch and Redis require passwords, set in `.env`
  (gitignored). The app, Kibana and the host-side scripts read them from the environment,
  and no password is passed on a command line.
- **Least privilege.** The app connects to Elasticsearch as `diaygeia_app`, which can only
  read the `diaygeia` index; the indexing scripts use `diaygeia_loader`, which can only
  create and fill that index. The `elastic` superuser is used only by the setup step and
  to log in to Kibana.
- **No exposed services.** Redis is reachable only on the internal Docker network;
  Elasticsearch, Kibana and the UI listen on `127.0.0.1` only.
- **Isolated sessions.** Each browser session sees only its own chats — nothing is
  shared on disk, and the session id is generated server-side (never taken from the
  URL). The bot's per-session history in Redis is stored under `session:<uuid>` keys
  (only well-formed UUIDs are accepted) and expires after 24 h (`SESSION_TTL_SECONDS`).
  Chats kept by versions older than October 2026 don't expire; remove them once with the
  cleanup in [step 3 of Running](#3-build-and-start-the-stack).
- **No secrets in images.** The image is built from an explicit file list: the Python
  code, the UI's images and theme, `requirements.txt` and, if you've warmed it, the
  organisation-name cache (`.dockerignore` is an allow-list). `.env`, `secrets/` and
  any other local files never reach it; the GCP key is mounted at runtime instead.
- **Generic error messages.** When something fails, visitors see only a short generic
  message; the details go to the server log (`docker compose logs streamlit`).
- **Deploying publicly?** Don't publish the service ports. Put the UI behind a reverse
  proxy with TLS (and authentication if access should be restricted), and keep
  Elasticsearch and Redis on the internal network.

---

## Data-processing notebook

`Diaygeia.ipynb` contains exploration and preprocessing for Diavgeia data.
Open it locally with Jupyter, or run a one-off Jupyter container against the
project deps.

---

## Research

This assistant accompanies our dataset-and-RAG paper, which introduces a
**1-million-document** open corpus of Greek government decisions (normalized
metadata + Markdown text), a reproducible extraction pipeline with a comparative
OCR/VLM benchmark, a Greek **boilerplate-extraction** method, and the
evidence-grounded **RAG task** this assistant implements.

> G. Antoniou, G. Filandrianos, A. Vlachos, G. Stamou, L. Kollimenos,
> K. Skianis, M. Vazirgiannis.
> *A Greek Government Decisions Dataset for Public-Sector Analysis and Insight.*
> arXiv:2512.05647, 2025. — https://arxiv.org/abs/2512.05647

> **Note:** an extended version of the paper (with the full extraction benchmark
> and an online-demo appendix) is currently under review; this section will be
> updated when it becomes public.

```bibtex
@article{antoniou2025diavgeia,
  title   = {A Greek Government Decisions Dataset for Public-Sector Analysis and Insight},
  author  = {Antoniou, Giorgos and Filandrianos, Giorgos and Vlachos, Aggelos and Stamou, Giorgos and Kollimenos, Lampros and Skianis, Konstantinos and Vazirgiannis, Michalis},
  journal = {arXiv preprint arXiv:2512.05647},
  year    = {2025}
}
```

---

## Acknowledgements

- [Διαύγεια / Diavgeia](https://diavgeia.gov.gr) — built and operated by **OTS (Open Technology Services)**
- [Google Gemini](https://ai.google.dev/) · [Vertex AI](https://cloud.google.com/vertex-ai)
- [Elasticsearch](https://www.elastic.co) · [Streamlit](https://streamlit.io)
- [EELLAK](https://eellak.gr)

---

## License

This project uses two licenses, one for code and one for documentation:

- **Source code** — [**EUPL v1.2**](LICENSE) (European Union Public Licence).
- **Documentation** (README, wiki, reports, diagrams and other non-code content) —
  [**CC BY-SA 4.0**](LICENSE-docs.md) ([summary](https://creativecommons.org/licenses/by-sa/4.0/)).

The bundled/open dataset is redistributed under its own upstream license (see the dataset card). 
