"""Model runtime abstraction: Microsoft Foundry Local or Ollama.

The RAG pipeline needs exactly two operations from a local model runtime -
embedding text and running a chat completion - so those two are all this module
exposes. Everything above it (ingestion, retrieval, QC, the UIs) is runtime-
agnostic and does not import `ollama` or the Foundry SDK directly.

Which backend is used is decided by `PROVIDER` in config.py, overridable per run
with the RAG_PROVIDER environment variable:

    RAG_PROVIDER=foundry  python src/main.py

Both backends are lazy-imported, so neither SDK needs to be installed unless the
matching backend is actually selected.

Note on the two backends' models: they use different embedding models, which
produce vectors of different dimensions. A database indexed with one backend is
therefore not readable by the other - ingest.py records the embedding model in
the database and retrieval.py refuses to score against a mismatched one, telling
the user to re-index.
"""
from config import (
    FOUNDRY_CHAT_MODEL,
    FOUNDRY_EMBEDDING_MODEL,
    OLLAMA_CHAT_MODEL,
    OLLAMA_EMBEDDING_MODEL,
    PROVIDER,
)


class OllamaBackend:
    """Local inference through the Ollama daemon (http://localhost:11434)."""

    name = "Ollama"
    hint = "Make sure the Ollama app is running in the background."

    def __init__(self, chat_model: str, embedding_model: str):
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    def embed(self, texts: list[str]) -> list[list[float]]:
        import ollama

        # Ollama embeds a whole list in one call - much faster during ingestion
        # than one HTTP round trip per chunk.
        response = ollama.embed(model=self.embedding_model, input=texts)
        return response["embeddings"]

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        import ollama

        response = ollama.chat(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"]


class FoundryLocalBackend:
    """Local inference through Microsoft Foundry Local.

    Foundry Local runs an on-device service exposing an OpenAI-compatible API, so
    the calls below are plain OpenAI SDK calls pointed at a localhost endpoint -
    no cloud account, no network traffic. The FoundryLocalManager starts the
    service, downloads the model on first use, and resolves an alias (e.g.
    "phi-3.5-mini") to the concrete variant best suited to this machine's
    hardware (CPU/GPU/NPU), which is why the model id passed to the API comes
    from `get_model_info()` rather than being hardcoded.
    """

    name = "Foundry Local"
    hint = "Make sure Foundry Local is installed ('foundry --version') and can start its service."

    def __init__(self, chat_alias: str, embedding_alias: str):
        # Named chat_model/embedding_model to match OllamaBackend, even though
        # for Foundry Local these are aliases resolved to real ids at call time.
        self.chat_model = chat_alias
        self.embedding_model = embedding_alias
        self._client = None
        self._manager = None
        self._model_ids: dict[str, str] = {}

    def _connect(self):
        """Start/attach to the Foundry Local service on first use. Deferred so
        that merely importing this module doesn't spin up a model service."""
        if self._client is not None:
            return

        try:
            from foundry_local import FoundryLocalManager
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "Foundry Local backend selected but its packages are missing. "
                "Install them with: pip install -r requirements-foundry.txt"
            ) from e

        try:
            # Bootstraps the service and loads the chat model.
            manager = FoundryLocalManager(self.chat_model)
            client = OpenAI(base_url=manager.endpoint, api_key=manager.api_key)
        except Exception as e:
            raise RuntimeError(
                f"Could not start Foundry Local ({e}). Check that Foundry Local is "
                "installed ('foundry --version') and that the service can run."
            ) from e

        self._manager = manager
        self._client = client

    def _model_id(self, alias: str) -> str:
        """Resolve an alias to the hardware-specific model id, downloading and
        loading the model the first time it is requested."""
        if alias in self._model_ids:
            return self._model_ids[alias]

        self._connect()
        if alias == self.chat_model:
            # Already downloaded and loaded by the manager's bootstrap.
            info = self._manager.get_model_info(alias, raise_on_not_found=True)
        else:
            # Any other model (i.e. the embedding model) has to be requested
            # explicitly; download_model is a no-op once it is in the cache.
            self._manager.download_model(alias)
            info = self._manager.load_model(alias)

        self._model_ids[alias] = info.id
        return self._model_ids[alias]

    def embed(self, texts: list[str]) -> list[list[float]]:
        model_id = self._model_id(self.embedding_model)
        response = self._client.embeddings.create(model=model_id, input=texts)
        return [item.embedding for item in response.data]

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        model_id = self._model_id(self.chat_model)
        response = self._client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content


_BACKENDS = {
    "ollama": lambda: OllamaBackend(OLLAMA_CHAT_MODEL, OLLAMA_EMBEDDING_MODEL),
    "foundry": lambda: FoundryLocalBackend(FOUNDRY_CHAT_MODEL, FOUNDRY_EMBEDDING_MODEL),
}

_backend = None


def get_backend():
    """The single model runtime for this process (created once, then reused)."""
    global _backend
    if _backend is None:
        if PROVIDER not in _BACKENDS:
            raise RuntimeError(
                f"Unknown provider {PROVIDER!r}. Set RAG_PROVIDER to one of: "
                + ", ".join(sorted(_BACKENDS))
            )
        _backend = _BACKENDS[PROVIDER]()
    return _backend


def embedding_model_id() -> str:
    """Identifies which embeddings are in the database, e.g. "ollama:bge-m3".
    Stored at ingestion time and checked at query time - see module docstring."""
    backend = get_backend()
    return f"{PROVIDER}:{backend.embedding_model}"


def describe() -> str:
    """Human-readable runtime description for the UI/CLI."""
    backend = get_backend()
    return f"{backend.name} ({backend.chat_model})"


def failure_hint() -> str:
    """What to check when a call to the runtime fails - differs per backend."""
    return get_backend().hint
