# API, Config & CLI Index
Raw sources: `SPEC.md`, `config.example.toml` (`74L`), `src/plexsub/{cli,webhook,postprocess,opensubtitles}.py`.

## 1. `SPEC.md` & `config.example.toml` Line Directory
- **`SPEC.md`**: `L3` Overview | `L12` Dependencies | `L31` Shared Contracts (`models.py`) | `L128` Config Schema | `L208` SQLite Schema (`L253` `JobStore` API) | `L278` `plex.py` | `L295` `transcribe.py` | `L309` `postprocess.py` | `L318` `webhook.py` | `L329` `worker.py` + CLI | `L350` `local.py` + `opensubtitles.py` + `sync.py`
- **`config.example.toml` (`74L`)**: `L1-8` `[plex]` | `L10-22` `[subtitles]` | `L24-37` `[asr]` | `L39-48` `[ollama]` | `L50-66` `[opensubtitles]` | `L68-71` `[webhook]` | `L73-74` `[storage]`
- **Env overrides (`config.py`)**: `PLEXSUB_CONFIG`, `PLEXSUB_PLEX_TOKEN` (fallback: `PLEX_TOKEN`), `PLEXSUB_WEBHOOK_SECRET`, `PLEXSUB_OPENSUBTITLES_API_KEY`, `PLEXSUB_OPENSUBTITLES_USERNAME`, `PLEXSUB_OPENSUBTITLES_PASSWORD`

## 2. HTTP Endpoints
| Service | Method & Path | Purpose / Key Constraints | Source |
|---|---|---|---|
| Webhook (`plexsub`) | `POST /webhook/plex` | Multipart `payload` JSON; optional `?token=`; dispatches `library.new` | `src/plexsub/webhook.py` |
| Webhook (`plexsub`) | `GET /health` | Liveness check (`{"status": "ok"}`) | `src/plexsub/webhook.py` |
| Ollama | `POST /api/chat` | `format: "json"`, `stream: false`, `think`, `options.temperature` | `src/plexsub/postprocess.py` |
| OpenSubtitles REST v1 | `POST /api/v1/login` | `Api-Key` + `User-Agent`; returns Bearer JWT, dynamic `base_url`, quota | `src/plexsub/opensubtitles.py` |
| OpenSubtitles REST v1 | `GET /api/v1/infos/user` | Reads `remaining_downloads` if omitted on login | `src/plexsub/opensubtitles.py` |
| OpenSubtitles REST v1 | `GET /api/v1/subtitles` | Free search (`ai/machine_translated=exclude`, `moviehash`, `query`, S/E) | `src/plexsub/opensubtitles.py` |
| OpenSubtitles REST v1 | `POST /api/v1/download` | Spends daily quota; returns signed CDN `link` + `remaining` | `src/plexsub/opensubtitles.py` |
| OpenSubtitles REST v1 | `DELETE /api/v1/logout` | Best-effort JWT cleanup in `close()` | `src/plexsub/opensubtitles.py` |

## 3. CLI Commands (`src/plexsub/cli.py`)
- `plexsub sync (--all | --new [--since EXPR]) [--library NAME] [--dry-run] [--force] [--limit N]`
- `plexsub serve [--catchup] [--host HOST] [--port PORT]`
- `plexsub retry [--max-attempts N] [--limit N]`
- `plexsub status [--errors N]`
- `plexsub scan ROOT_DIR [--extract-only] [--check-existing/--no-check-existing] [--asr/--no-asr] [--force] [--dry-run] [--limit N]`
- `plexsub translate TARGET_PATH [--model NAME] [--target-lang LANG] [--only-non-latin/--all-srts] [--dry-run]`
- `plexsub analyze ROOT_DIR [--asr-since EPOCH] [--force]`
- `plexsub upgrade ROOT_DIR [--max-downloads N] [--priority risk|movies|anime|series] [--dry-run]`
