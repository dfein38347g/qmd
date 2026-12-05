/**
 * remote-llm.ts - OpenAI-compatible remote embedding & reranking backend
 *
 * Implements the LLM interface by calling HTTP endpoints (vLLM, Ollama, OpenAI, etc.).
 * Supports embedding, optional reranking, and optional chat-based query expansion.
 * Text generation remains local-only through HybridLLM.
 */

import type {
  LLM,
  EmbedOptions,
  EmbeddingResult,
  GenerateOptions,
  GenerateResult,
  ModelInfo,
  LLMExpandQueryOptions,
  Queryable,
  QueryType,
  RerankDocument,
  RerankDocumentResult,
  RerankOptions,
  RerankResult,
} from "./llm.js";
import { RemoteEmbedder, type RemoteEmbedOptions } from "./remote-embed.js";

// =============================================================================
// Configuration
// =============================================================================

export type RemoteLLMConfig = {
  /** Base URL for embedding endpoint (e.g. http://gpu-host:8000/v1) */
  embedApiUrl: string;
  /** Model name for embedding (e.g. BAAI/bge-m3) */
  embedApiModel: string;
  /** Optional bearer token for embedding endpoint */
  embedApiKey?: string;
  /** Base URL for rerank endpoint (defaults to embedApiUrl) */
  rerankApiUrl?: string;
  /** Model name for reranking */
  rerankApiModel?: string;
  /** Optional bearer token for rerank endpoint */
  rerankApiKey?: string;
  /** Base URL for query-expansion endpoint (defaults to embedApiUrl). Hits POST <url>/chat/completions. */
  expandApiUrl?: string;
  /** Model name for query expansion (any chat-completion model). */
  expandApiModel?: string;
  /** Optional bearer token for expand endpoint. */
  expandApiKey?: string;
  /** Connect timeout in ms (default: 5000) */
  connectTimeoutMs?: number;
  /** Read timeout for embedding in ms (default: 30000) */
  embedReadTimeoutMs?: number;
  /** Read timeout for reranking in ms (default: 60000) */
  rerankReadTimeoutMs?: number;
  /** Read timeout for query expansion in ms (default: 30000) */
  expandReadTimeoutMs?: number;
  /** Max texts per embed HTTP request (default: 32) */
  maxBatchSize?: number;
};

// =============================================================================
// Circuit Breaker
// =============================================================================

type CircuitState = "closed" | "open" | "half-open";

class CircuitBreaker {
  private state: CircuitState = "closed";
  private failures = 0;
  private lastFailureTime = 0;
  private halfOpenProbeInFlight = false;
  private readonly maxFailures: number;
  private readonly cooldownMs: number;

  constructor(maxFailures = 3, cooldownMs = 10 * 60 * 1000) {
    this.maxFailures = maxFailures;
    this.cooldownMs = cooldownMs;
  }

  canAttempt(): boolean {
    if (this.state === "closed") return true;
    if (this.state === "open") {
      if (Date.now() - this.lastFailureTime >= this.cooldownMs) {
        this.state = "half-open";
        this.halfOpenProbeInFlight = true;
        return true;
      }
      return false;
    }
    // half-open: allow one probe at a time
    if (!this.halfOpenProbeInFlight) {
      this.halfOpenProbeInFlight = true;
      return true;
    }
    return false;
  }

  onSuccess(): void {
    this.state = "closed";
    this.failures = 0;
    this.halfOpenProbeInFlight = false;
  }

  onFailure(): void {
    this.failures++;
    this.lastFailureTime = Date.now();
    this.halfOpenProbeInFlight = false;
    if (this.state === "half-open" || this.failures >= this.maxFailures) {
      this.state = "open";
    }
  }

  getState(): CircuitState {
    return this.state;
  }
}

/** Floor for halve-truncating a single oversized document during rerank recovery. */
const RERANK_MIN_DOC_CHARS = 32;

/** RemoteEmbedder's hard cap on inputs per request (see src/remote-embed.ts). */
const REMOTE_EMBED_MAX_INPUTS = 64;

/**
 * True when a rerank request failed because the payload exceeded what the
 * server/model can process (the whole batch, or a single very long document).
 * Drives batch-splitting recovery; non-oversized errors propagate instead so
 * the circuit breaker can react and HybridLLM can fail the call.
 */
function isOversizedRerankError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  const m = err.message.toLowerCase();
  return m.includes("too large to process")
    || m.includes("payload too large")
    || m.includes(" 413")
    || m.includes("context length")
    || m.includes("maximum context")
    || m.includes("too long");
}

// =============================================================================
// RemoteLLM
// =============================================================================

export class RemoteLLM implements LLM {
  private readonly config: Required<
    Pick<RemoteLLMConfig, "embedApiUrl" | "embedApiModel" | "connectTimeoutMs" | "embedReadTimeoutMs" | "rerankReadTimeoutMs" | "maxBatchSize">
  > & RemoteLLMConfig;

  private readonly embedBreaker = new CircuitBreaker();
  private readonly rerankBreaker = new CircuitBreaker();
  private readonly expandBreaker = new CircuitBreaker();
  private expectedDimensions: number | null = null;
  /** Upstream's OpenAI-compatible embedder; owns the /embeddings wire path. */
  private readonly embedder: RemoteEmbedder;

  constructor(config: RemoteLLMConfig) {
    this.config = {
      connectTimeoutMs: 5000,
      embedReadTimeoutMs: 30000,
      rerankReadTimeoutMs: 60000,
      maxBatchSize: 32,
      ...config,
    };
    this.embedder = new RemoteEmbedder(
      buildRemoteEmbedUri(this.config),
      remoteEmbedderOptions(this.config),
    );
  }

  get embedModelName(): string {
    return this.config.embedApiModel;
  }

  /** Rerank model — defaults to the embedding model when no separate rerank model is configured. */
  get rerankModelName(): string {
    return this.config.rerankApiModel || this.config.embedApiModel;
  }

  /** Remote backend exposes no local generation model; use the embed model as a placeholder identifier. */
  get generateModelName(): string {
    return this.config.embedApiModel;
  }

  get expandModelName(): string {
    return this.config.expandApiModel || this.config.embedApiModel;
  }

  get usesRemoteEmbedding(): boolean {
    return true;
  }

  /** True when expandApiModel is configured and remote query expansion is available. */
  get supportsExpand(): boolean {
    return !!this.config.expandApiModel;
  }

  /** True when rerankApiModel is configured and remote reranking is available. */
  get supportsRerank(): boolean {
    return !!this.config.rerankApiModel;
  }

  /**
   * Remote backends have no local tokenizer. HybridLLM proxies tokenize/detokenize
   * to the local LlamaCpp; bare RemoteLLM use will throw.
   */
  async tokenize(_text: string): Promise<readonly never[]> {
    throw new Error("RemoteLLM.tokenize is unavailable; use HybridLLM to access the local tokenizer.");
  }

  async detokenize(_tokens: readonly never[]): Promise<string> {
    throw new Error("RemoteLLM.detokenize is unavailable; use HybridLLM to access the local tokenizer.");
  }

  // ---------------------------------------------------------------------------
  // Embedding
  // ---------------------------------------------------------------------------

  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    const results = await this.embedBatch([text], options);
    return results[0] ?? null;
  }

  async embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]> {
    if (texts.length === 0) return [];

    if (!this.embedBreaker.canAttempt()) {
      throw new Error(
        `Remote embedding circuit breaker is open — endpoint ${this.config.embedApiUrl} is unavailable. ` +
        `Will retry after cooldown.`
      );
    }

    // RemoteEmbedder hard-caps a request at 64 inputs; the configured batch
    // size may be larger, so the effective chunk is the smaller of the two.
    const batchSize = Math.min(this.config.maxBatchSize, REMOTE_EMBED_MAX_INPUTS);
    const results: (EmbeddingResult | null)[] = [];

    for (let i = 0; i < texts.length; i += batchSize) {
      const chunk = texts.slice(i, i + batchSize);
      try {
        const vectors = await this.embedder.embedBatch(chunk, options?.signal, this.config.embedReadTimeoutMs);
        // Cross-call dimension check (kept from the fork's HTTP implementation):
        // a model swap behind the same endpoint must not mix vector spaces.
        if (vectors.length > 0) {
          const dim = vectors[0]!.length;
          if (this.expectedDimensions === null) {
            this.expectedDimensions = dim;
          } else if (dim !== this.expectedDimensions) {
            throw new Error(
              `Embedding dimension mismatch: expected ${this.expectedDimensions}, got ${dim}. ` +
              `This usually means the remote model changed.`
            );
          }
        }
        this.embedBreaker.onSuccess();
        // Ruling: results stay tagged with the plain configured model name —
        // never RemoteEmbedder.modelName (remote-openai:<sha256>) — so
        // production vectors keep their existing tag and need no re-embed.
        results.push(...vectors.map(vector => ({
          embedding: vector,
          model: this.config.embedApiModel,
        })));
      } catch (err) {
        // A caller-initiated abort is not endpoint unavailability; the fork's
        // HTTP path ignored caller signals entirely, so the breaker must not
        // be penalized for cancellations either.
        if (!options?.signal?.aborted) {
          this.embedBreaker.onFailure();
        }
        throw err;
      }
    }

    return results;
  }

  // ---------------------------------------------------------------------------
  // Reranking
  // ---------------------------------------------------------------------------

  async rerank(query: string, documents: RerankDocument[], _options?: RerankOptions): Promise<RerankResult> {
    const rerankUrl = this.config.rerankApiUrl || this.config.embedApiUrl;
    const rerankModel = this.config.rerankApiModel;
    const rerankKey = this.config.rerankApiKey || this.config.embedApiKey;

    if (!rerankModel) {
      throw new Error("Remote reranking requires rerankApiModel to be configured");
    }

    if (!this.rerankBreaker.canAttempt()) {
      throw new Error(
        `Remote rerank circuit breaker is open — endpoint ${rerankUrl} is unavailable. ` +
        `Will retry after cooldown.`
      );
    }

    const url = normalizeUrl(rerankUrl, "/rerank");
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (rerankKey) {
      headers["Authorization"] = `Bearer ${rerankKey}`;
    }

    // One rerank request for a slice of `documents` starting at `start`.
    // Response indices are local to the submitted slice, so they are remapped
    // to original document positions via `start`. The RAW relevance_score is
    // returned; score normalization happens once in the caller (see below) so
    // the logit-vs-probability decision is consistent across recovered batches.
    const rerankBatch = async (
      batch: RerankDocument[],
      start: number,
    ): Promise<RerankDocumentResult[]> => {
      const response = await fetchWithTimeout(url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          model: rerankModel,
          query,
          documents: batch.map(d => d.text),
        }),
      }, this.config.rerankReadTimeoutMs);

      if (!response.ok) {
        const errText = await response.text().catch(() => "");
        throw new Error(`Rerank API returned ${response.status}: ${errText}`);
      }

      const json = await response.json() as {
        results: { index: number; relevance_score: number }[];
      };

      return json.results.map(r => {
        const documentIndex = start + r.index;
        return {
          file: documents[documentIndex]!.file,
          score: r.relevance_score, // raw; normalized once in the caller
          index: documentIndex,
        };
      });
    };

    // Recovery for servers that reject an over-large rerank payload (the batch
    // or a single very long document exceeds the model's context). On an
    // oversized error we bisect the batch; a single oversized document is
    // halve-truncated down to a floor and re-scored on the truncated text.
    // Adapted from the recovery in tobi/qmd#619 (loopyd). Non-oversized errors
    // propagate so the circuit breaker can react and the caller can fail.
    const scoreBatch = async (
      batch: RerankDocument[],
      start: number,
    ): Promise<RerankDocumentResult[]> => {
      try {
        return await rerankBatch(batch, start);
      } catch (err) {
        if (!isOversizedRerankError(err) || batch.length === 0) {
          throw err;
        }
        if (batch.length === 1) {
          const doc = batch[0]!;
          const nextLength = Math.max(RERANK_MIN_DOC_CHARS, Math.floor(doc.text.length / 2));
          if (doc.text.length <= RERANK_MIN_DOC_CHARS || nextLength >= doc.text.length) {
            throw err;
          }
          return scoreBatch([{ ...doc, text: doc.text.slice(0, nextLength) }], start);
        }
        const mid = Math.ceil(batch.length / 2);
        const left = await scoreBatch(batch.slice(0, mid), start);
        const right = await scoreBatch(batch.slice(mid), start + mid);
        return [...left, ...right];
      }
    };

    try {
      const merged = await scoreBatch(documents, 0);

      // Normalize once, over the full merged set, so the decision is consistent
      // even when oversized-recovery split the request into sub-batches.
      //
      // Cross-encoder rerankers exposed via llama.cpp's /v1/rerank (notably
      // bge-reranker-v2-m3, BAAI/bge-reranker-large, jina-reranker-v2) emit
      // log-odds (~−10..+10), which the qmd consumer (store.ts blend formula +
      // the --min-score 0.3 default) would otherwise read as sub-zero
      // probabilities and drop. We map those into [0,1] with sigmoid
      // σ(x)=1/(1+e^-x) (monotonic, so ordering is preserved).
      //
      // But Cohere/Voyage-style endpoints already return probabilities in [0,1];
      // sigmoid would distort those (0.9→0.71, 0.01→0.50) and skew min-score
      // filtering. So normalize ONLY when logit-range values are actually present
      // (any score < 0 or > 1). (A logit reranker whose scores for a query all
      // land within [0,1] is left as-is; an explicit per-endpoint normalization
      // config could remove that ambiguity as a follow-up.)
      const needsSigmoid = merged.some(r => r.score < 0 || r.score > 1);
      const results = needsSigmoid
        ? merged.map(r => ({ ...r, score: 1 / (1 + Math.exp(-r.score)) }))
        : merged;

      // Recovery merges sub-batches out of global rank order; sort for a coherent
      // final ranking (no-op on the common single-request path).
      results.sort((a, b) => b.score - a.score);
      this.rerankBreaker.onSuccess();
      return { results, model: rerankModel };
    } catch (err) {
      this.rerankBreaker.onFailure();
      throw err;
    }
  }

  // ---------------------------------------------------------------------------
  // Unsupported operations (these require local models)
  // ---------------------------------------------------------------------------

  async generate(_prompt: string, _options?: GenerateOptions): Promise<GenerateResult | null> {
    throw new Error("RemoteLLM does not support text generation — use HybridLLM to route generation to a local backend");
  }

  async modelExists(_model: string): Promise<ModelInfo> {
    return { name: this.config.embedApiModel, exists: true };
  }

  async expandQuery(
    query: string,
    options?: LLMExpandQueryOptions,
  ): Promise<Queryable[]> {
    const expandUrl = this.config.expandApiUrl || this.config.embedApiUrl;
    const expandModel = this.config.expandApiModel;
    const expandKey = this.config.expandApiKey || this.config.embedApiKey;
    const includeLexical = options?.includeLexical ?? true;
    const intent = options?.intent;

    // Shared fallback shape for RemoteLLM without a configured expand model.
    // When remote expansion is configured but unavailable or unusable, throw
    // so HybridLLM can fall back to local expansion instead.
    const defaultFallback = (): Queryable[] => {
      const triple: Queryable[] = [
        { type: "hyde", text: `Information about ${query}` },
        { type: "lex", text: query },
        { type: "vec", text: query },
      ];
      return includeLexical ? triple : triple.filter(q => q.type !== "lex");
    };

    if (!expandModel) {
      // Configured to use remote but no expand model set → safe default.
      options?.onModelUsed?.(this.expandModelName);
      return defaultFallback();
    }

    if (!this.expandBreaker.canAttempt()) {
      throw new Error(
        `Remote expand circuit breaker is open — endpoint ${expandUrl} is unavailable. ` +
        `Will retry after cooldown.`
      );
    }

    // Prompt the chat model to emit the lex/vec/hyde format that
    // LocalLLM.expandQuery produces via grammar-constrained sampling.
    // Without llama.cpp grammar we have to ask politely; parsing below is
    // tolerant of small variations but rejects unusable output so HybridLLM
    // can fall back to local expansion.
    const systemPrompt =
      "You expand search queries for a hybrid retrieval system. " +
      "The input is often a long raw user message with conversational filler, " +
      "instructions, pasted logs or changelogs, and typos. First distill the " +
      "core search intent: the specific entities, technologies, tasks, and " +
      "problems. Build every variant from that distilled intent only — drop " +
      "filler and pasted document text, keep the 2-4 most distinctive terms. " +
      "Output 3 to 6 query variants, one per line, each prefixed with its type. " +
      "Types:\n" +
      "  lex  - keyword/BM25-friendly phrasing (extract distinctive terms)\n" +
      "  vec  - semantic embedding-friendly phrasing (paraphrase intent)\n" +
      "  hyde - a hypothetical answer or document passage that would match the query\n" +
      "\n" +
      "Format strictly as:\n" +
      "<type>: <variant>\n" +
      "\n" +
      "No preamble, no explanation, no blank lines. Every line MUST start with " +
      "exactly 'lex: ', 'vec: ', or 'hyde: '. Each variant should contain at " +
      "least one term from the original query.";

    const userPrompt = intent
      ? `Expand this search query: ${query}\nQuery intent: ${intent}`
      : `Expand this search query: ${query}`;

    const url = normalizeUrl(expandUrl, "/chat/completions");
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (expandKey) headers["Authorization"] = `Bearer ${expandKey}`;

    const body = JSON.stringify({
      model: expandModel,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
      // Deterministic expansion: the recall pool must be stable across runs
      // for the same query (temp 0.7 produced run-to-run-different pools).
      temperature: 0,
      top_p: 0.8,
      // Keyword-distilled variants are short; a smaller budget also shortens
      // how long this request occupies the expand model's queue.
      max_tokens: 400,
    });

    let content = "";
    try {
      const response = await fetchWithTimeout(
        url,
        { method: "POST", headers, body },
        this.config.expandReadTimeoutMs ?? 30000,
      );
      if (!response.ok) {
        const errText = await response.text().catch(() => "");
        throw new Error(`Expand API returned ${response.status}: ${errText}`);
      }
      const json = (await response.json()) as {
        choices?: { message?: { content?: string } }[];
      };
      content = json.choices?.[0]?.message?.content ?? "";
    } catch (err) {
      this.expandBreaker.onFailure();
      // Network error, timeout, or non-2xx. Let HybridLLM fall back to local
      // query expansion when available; bare RemoteLLM callers see the failure.
      throw err;
    }

    // Parse — mirror LocalLLM's parsing exactly so downstream sees consistent
    // shapes regardless of which backend produced the expansion.
    const lines = content.trim().split("\n");
    const queryLower = query.toLowerCase();
    const queryTerms = queryLower
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter(Boolean);

    const hasQueryTerm = (text: string): boolean => {
      const lower = text.toLowerCase();
      if (queryTerms.length === 0) return true;
      return queryTerms.some(term => lower.includes(term));
    };

    const queryables: Queryable[] = lines
      .map((line): Queryable | null => {
        const colonIdx = line.indexOf(":");
        if (colonIdx === -1) return null;
        const type = line.slice(0, colonIdx).trim().toLowerCase();
        if (type !== "lex" && type !== "vec" && type !== "hyde") return null;
        const text = line.slice(colonIdx + 1).trim();
        if (!text) return null;
        if (!hasQueryTerm(text)) return null;
        return { type: type as QueryType, text };
      })
      .filter((q): q is Queryable => q !== null);

    const filtered = includeLexical
      ? queryables
      : queryables.filter(q => q.type !== "lex");

    if (filtered.length > 0) {
      this.expandBreaker.onSuccess();
      options?.onModelUsed?.(this.expandModelName);
      return filtered;
    }

    this.expandBreaker.onFailure();
    throw new Error("Expand API returned no parseable query expansions");
  }

  async dispose(): Promise<void> {
    // Nothing to dispose for HTTP client
  }
}

// =============================================================================
// Helpers
// =============================================================================

/**
 * Package the fork's (embedApiUrl, embedApiModel) config into upstream's
 * canonical `http[s]://base#model-id` URI for RemoteEmbedder. The model name
 * is percent-encoded so names containing URI-special characters survive the
 * round trip (parseRemoteEmbedUri decodes the fragment).
 */
function buildRemoteEmbedUri(config: RemoteLLMConfig): string {
  return `${config.embedApiUrl.replace(/\/+$/, "")}#${encodeURIComponent(config.embedApiModel)}`;
}

/**
 * Upstream's security model keeps the credential an env-var NAME reference.
 * Wire QMD_EMBED_API_KEY only when the fork actually has a key configured:
 * keyless self-hosted endpoints (the common case, and production's) must not
 * trip postModelJson's "Remote model credential unavailable" guard. A key
 * that exists only in YAML cannot be expressed as an env reference; it
 * surfaces as that guard's error instead of being silently dropped.
 */
function remoteEmbedderOptions(config: RemoteLLMConfig): RemoteEmbedOptions {
  return config.embedApiKey ? { apiKeyEnv: "QMD_EMBED_API_KEY" } : {};
}

/**
 * Normalize a base URL and append a path, handling trailing slashes.
 */
function normalizeUrl(baseUrl: string, path: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  return `${base}${path}`;
}

/**
 * Fetch with a timeout using AbortSignal.timeout().
 */
async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<Response> {
  return fetch(url, {
    ...init,
    signal: AbortSignal.timeout(timeoutMs),
  });
}

// =============================================================================
// Configuration from environment
// =============================================================================

/**
 * Create a RemoteLLMConfig from environment variables and optional YAML config.
 * Returns null if remote embedding is not configured.
 */
export function remoteConfigFromEnv(yamlModels?: {
  embed_api_url?: string;
  embed_api_model?: string;
  embed_api_key?: string;
  rerank_api_url?: string;
  rerank_api_model?: string;
  rerank_api_key?: string;
  expand_api_url?: string;
  expand_api_model?: string;
  expand_api_key?: string;
}): RemoteLLMConfig | null {
  const embedApiUrl = process.env.QMD_EMBED_API_URL || yamlModels?.embed_api_url;
  const embedApiModel = process.env.QMD_EMBED_API_MODEL || yamlModels?.embed_api_model;

  // Neither set → remote mode not requested; caller uses the local backend.
  if (!embedApiUrl && !embedApiModel) return null;

  // Exactly one set → a misconfiguration that would otherwise silently install
  // the local backend (and skip the remote pre-flight probe), so indexing would
  // quietly run on the wrong embeddings. Fail fast so the operator notices.
  if (!embedApiUrl || !embedApiModel) {
    const present = embedApiUrl ? "embed_api_url (QMD_EMBED_API_URL)" : "embed_api_model (QMD_EMBED_API_MODEL)";
    const missing = embedApiUrl ? "embed_api_model (QMD_EMBED_API_MODEL)" : "embed_api_url (QMD_EMBED_API_URL)";
    throw new Error(
      `Incomplete remote embedding configuration: ${present} is set but ${missing} is missing. ` +
      `Set both to use a remote backend, or neither to use the local model.`
    );
  }

  return {
    embedApiUrl,
    embedApiModel,
    embedApiKey: process.env.QMD_EMBED_API_KEY || yamlModels?.embed_api_key,
    rerankApiUrl: process.env.QMD_RERANK_API_URL || yamlModels?.rerank_api_url,
    rerankApiModel: process.env.QMD_RERANK_API_MODEL || yamlModels?.rerank_api_model,
    rerankApiKey: process.env.QMD_RERANK_API_KEY || yamlModels?.rerank_api_key,
    expandApiUrl: process.env.QMD_EXPAND_API_URL || yamlModels?.expand_api_url,
    expandApiModel: process.env.QMD_EXPAND_API_MODEL || yamlModels?.expand_api_model,
    expandApiKey: process.env.QMD_EXPAND_API_KEY || yamlModels?.expand_api_key,
    connectTimeoutMs: parseEnvInt("QMD_REMOTE_CONNECT_TIMEOUT", 5000),
    embedReadTimeoutMs: parseEnvInt("QMD_REMOTE_READ_TIMEOUT", 30000),
    rerankReadTimeoutMs: parseEnvInt("QMD_REMOTE_RERANK_TIMEOUT", 60000),
    expandReadTimeoutMs: parseEnvInt("QMD_REMOTE_EXPAND_TIMEOUT", 30000),
    maxBatchSize: parseEnvInt("QMD_REMOTE_BATCH_SIZE", 32),
  };
}

function parseEnvInt(name: string, defaultValue: number): number {
  const val = process.env[name];
  if (!val) return defaultValue;
  const parsed = parseInt(val, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : defaultValue;
}
