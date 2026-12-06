# PLAN.md — LLM-WebToGraph Refactor & Modernization

## Current State Summary

| Area | Status |
|---|---|
| **Purpose** | Web/CSV → LLM extraction → Neo4j knowledge graph |
| **LLM** | OpenAI `ChatOpenAI` (gpt-3.5-turbo) via LangChain |
| **Extraction** | `create_extraction_chain` (schema.yml) — works but limited |
| **Better prompt** | `llm_prompter.py` exists with `create_structured_output_chain` + detailed prompt, but **unused** |
| **Neo4j** | Aura DB, credentials hardcoded in `config.yml` |
| **LangChain API** | **Deprecated imports** — `langchain.chat_models`, `langchain.graphs`, `CSVLoader` path |
| **Data handling** | Only sends last N chars of content (token limit workaround) |
| **Neo4jDumper** | Has `run()` (raw key-value dump) and `run2()` (proper graph doc), but only `run()` is called |
| **Model dir** | `src/Model/llama-2-7b/` gitignored, never used |
| **datapreprocessor.py** | Stub with empty `run()` |
| **Security** | Neo4j password in plaintext in `config.yml`, OpenAI key via env var (OK) |
| **Testing** | None |
| **Python** | 3.9 (per Dockerfile) |

---

## Proposed Changes (Prioritized)

### Phase 1 — Fix Critical Issues (P0)

#### 1.1 Remove hardcoded Neo4j password from config.yml
- **File:** `src/app/config.yml`
- **Action:** Remove plaintext password, load from env var `NEO4J_PASSWORD`
- **Impact:** Security — prevents credential leak in repo

#### 1.2 Fix deprecated LangChain imports
- **Files:** `llm.py`, `llm_prompter.py`, `Neo4jDumper.py`, `cypher_qa.py`, `Identity_retrival_for_csv.py`, `Identity_retrival_for_html.py`
- **Action:** Update to current LangChain import paths
  - `langchain.chat_models.ChatOpenAI` → `langchain_openai.ChatOpenAI`
  - `langchain.graphs.Neo4jGraph` → `langchain_neo4j.Neo4jGraph`
  - `langchain.document_loaders.csv_loader.CSVLoader` → `langchain_community.document_loaders.CSVLoader`
  - `langchain.chains.openai_functions.create_structured_output_chain` → `langchain.output_parsers.openai_functions.create_structured_output_chain`
  - `openai.error.RateLimitError` → `openai.RateLimitError`
- **Impact:** Code will actually run with modern LangChain

#### 1.3 Wire up Neo4jDumper.run2() instead of run()
- **File:** `Identity_retrival_for_csv.py`, `Identity_retrival_for_html.py`
- **Action:** Call `neo4j_instance.run2(data, document)` instead of `neo4j_instance.run(data=response)`
- **Impact:** Proper graph document insertion instead of raw key-value dump

### Phase 2 — Improve Extraction Pipeline (P1)

#### 2.1 Use LlmPrompter instead of Llm
- **File:** `main.py`, `Identity_retrival_for_csv.py`, `Identity_retrival_for_html.py`
- **Action:** Replace `Llm` usage with `LlmPrompter` — it has a superior prompt with:
  - Entity consistency rules
  - Node ID conventions (no integers)
  - Property format rules
  - Coreference resolution instructions
- **Impact:** Better quality knowledge graph extraction

#### 2.2 Fix chunking strategy
- **Files:** `Identity_retrival_for_csv.py`, `Identity_retrival_for_html.py`
- **Action:** Replace "last few chars" workaround with proper document chunking:
  - Use `RecursiveCharacterTextSplitter` or `CharacterTextSplitter`
  - Process each chunk through LLM
  - Merge results before Neo4j insertion
- **Impact:** Handle larger documents within token limits

#### 2.3 Add async processing for HTML sources
- **File:** `Identity_retrival_for_html.py`
- **Action:** Use `aiohttp`/`aiofiles` for parallel HTML fetching
- **Impact:** Faster scraping of multiple URLs

### Phase 3 — Code Quality (P2)

#### 3.1 Complete datapreprocessor.py
- **File:** `src/datalayer/datapreprocessor.py`
- **Action:** Implement proper document splitting/chunking logic
- **Impact:** Reusable preprocessing layer

#### 3.2 Add logging improvements
- **Files:** All service files
- **Action:** Add structured logging with request IDs, timing, and error context

#### 3.3 Add basic validation
- **Action:** Validate schema.yml structure, validate LLM response format
- **Impact:** Fail fast on bad data

### Phase 4 — Future Enhancements (P3)

#### 4.1 Support local LLMs (llama-2-7b)
- Uncomment and test HuggingFace model path
- Add config option for model backend

#### 4.2 Add tests
- Unit tests for extraction pipeline
- Integration tests for Neo4j insertion

#### 4.3 Add Docker Compose
- Include Neo4j container for local development
- Better env var management

---

## Execution Order

```nPhase 1.1 (config.yml security) ✅ DONE
Phase 1.2 (fix deprecated imports) ✅ DONE
Phase 1.3 (use run2 for proper graph insertion) ✅ DONE
Phase 2.1 (wire up LlmPrompter) ✅ DONE
Phase 2.2 (fix chunking) ✅ DONE
Phase 2.3 (async HTML fetching) ✅ DONE
Phase 3.1-3.3 (code quality)
Phase 4.x (future)
```

---

## Changes Made (Phase 1 Complete)

### config.yml
- Removed plaintext Neo4j password

### Neo4jDumper.py
- Password now read from `NEO4J_PASSWORD` env var
- `run()` marked as deprecated (no longer dumps raw key-value pairs)
- `run2()` is the proper graph document insertion method
- Removed unused `GraphDatabase` import
- `run2()` now reuses `self.graph` instead of creating a new connection

### llm.py & llm_prompter.py
- `langchain.chat_models.ChatOpenAI` → `langchain_openai.ChatOpenAI`
- `openai.error.RateLimitError` → `openai.RateLimitError`
- `llm_prompter.py`: `langchain.chains.openai_functions` → `langchain.output_parsers.openai_functions`

### Identity_retrival_for_csv.py
- Uses `LlmPrompter` instead of `Llm` (returns KnowledgeGraph objects)
- Calls `neo4j_instance.run2(data=kg, document=document)` instead of `run(data=response)`
- Uses `CSVLoader` from `langchain_community`
- Added empty document handling

### Identity_retrival_for_html.py
- Uses `LlmPrompter` instead of `Llm`
- Calls `neo4j_instance.run2(data=kg, document=document)` instead of `run(data=response)`
- Uses `AsyncHtmlLoader` and `BeautifulSoupTransformer` from `langchain_community`
- Added empty document handling
- Removed token-limit hack (last N chars)

### cypher_qa.py
- Added `langchain_openai` import

### requirements.txt
- Added `langchain-openai`, `langchain-community`, `langchain-neo4j`
- Reorganized for clarity

### Phase 2 Changes

#### datapreprocessor.py
- Implemented proper chunking with `RecursiveCharacterTextSplitter`
- Configurable `chunk_size` (default 1000) and `chunk_overlap` (default 200)
- `chunk_document()` and `chunk_documents()` methods for flexible usage
- Graceful fallback on chunking errors

#### Identity_retrival_for_csv.py
- Integrated DataPreprocessor for chunking
- Processes all chunks sequentially with error handling per chunk
- Added configurable chunk parameters to constructor

#### Identity_retrival_for_html.py
- Converted to async with `aload()` and `atransform_documents()`
- Uses `asyncio.gather()` for parallel URL processing
- Each URL's content is chunked and processed
- Added comprehensive error handling

#### main.py
- Added `asyncio` import
- `/generate_tags_from_html` endpoint now properly awaits async processing
- Added async/await pattern throughout

#### ui.py
- Improved feedback messages with ✅/❌ emojis
- Consistent button labels describing actions

## Notes

- **Branch:** Create from `main` → `refactor/modernize-pipeline`
- **Dependencies:** After updating imports, `requirements.txt` needs regeneration
- **Env vars needed:** `OPENAI_API_KEY`, `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`
- **Breaking changes:** Import path updates will break any external code depending on this repo
- **Model dir:** `src/Model/llama-2-7b/` is gitignored — can be re-enabled in Phase 4
