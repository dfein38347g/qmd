import type { ModelsConfig } from "./collections.js";
import { HybridLLM } from "./hybrid-llm.js";
import { LlamaCpp, type LLM, type LlamaCppConfig } from "./llm.js";
import { RemoteLLM, remoteConfigFromEnv, type RemoteLLMConfig } from "./remote-llm.js";
import { isRemoteEmbedModel, parseRemoteEmbedUri } from "./remote-embed.js";

/**
 * Resolve the ONE canonical remote-embed URI for the fork's RemoteLLM embed
 * path.
 *
 * Precedence (highest first):
 * 1. models.embed set to an http[s]://...#model-id URI (upstream-native form)
 *    → used directly.
 * 2. QMD_EMBED_API_URL + QMD_EMBED_API_MODEL env → `${url}#${model}`.
 * 3. YAML models.embed_api_url + embed_api_model → same synthesis.
 * 4. Nothing → null.
 *
 * Fail-fast on half-configured remote embedding matches remoteConfigFromEnv:
 * a URL without a model (or vice versa) would otherwise silently install the
 * local backend and skip the remote pre-flight probe, so indexing would run
 * on the wrong embeddings.
 *
 * NOTE: this resolver selects the embed ENDPOINT for the fork's RemoteLLM.
 * It does not by itself decide whether the fork's remote path is active —
 * see createConfiguredLLM. A bare models.embed http URI (with no
 * embed_api_url/embed_api_model) is intentionally left to LlamaCpp's native
 * RemoteEmbedder path, which carries embedOptions (dimensions/revision) and
 * does not require the local tokenizer that HybridLLM.truncateForEmbed needs.
 */
export function resolveRemoteEmbedUri(models?: ModelsConfig): string | null {
  const cfgUri = models?.embed;
  if (cfgUri && isRemoteEmbedModel(cfgUri)) return cfgUri;

  const url = process.env.QMD_EMBED_API_URL || models?.embed_api_url;
  const model = process.env.QMD_EMBED_API_MODEL || models?.embed_api_model;
  if (!url && !model) return null;
  if (!url || !model) {
    const present = url ? "embed_api_url (QMD_EMBED_API_URL)" : "embed_api_model (QMD_EMBED_API_MODEL)";
    const missing = url ? "embed_api_model (QMD_EMBED_API_MODEL)" : "embed_api_url (QMD_EMBED_API_URL)";
    throw new Error(
      `Incomplete remote embedding configuration: ${present} is set but ${missing} is missing. ` +
      `Set both to use a remote backend, or neither to use the local model.`
    );
  }
  return `${url}#${model}`;
}

/**
 * The fork's own remote-config keys from a parsed models section: the
 * *_api_* endpoint/key triplets plus embed_prompt_format.
 *
 * These keys select the remote endpoints and the remote prompt format; unlike
 * embedOptions/rerankOptions (custom model URIs/options behind the trust
 * gate) they carry no model URIs, so they may reach createConfiguredLLM even
 * when a project-local config is untrusted. Dropping them under an untrusted
 * config would silently fall back to local models — the exact failure mode
 * the fork's fail-fast remote config exists to prevent. Env vars are read
 * inside createConfiguredLLM regardless; this covers the YAML half.
 *
 * Returns undefined when the section carries none of the keys, so
 * createConfiguredLLM sees "no fork remote config" and stays local-only.
 */
export function forkRemoteConfigKeys(models?: ModelsConfig): ModelsConfig | undefined {
  if (!models) return undefined;
  const picked: ModelsConfig = {};
  let found = false;
  const copy = <K extends keyof ModelsConfig>(key: K): void => {
    if (models[key] !== undefined) {
      picked[key] = models[key];
      found = true;
    }
  };
  copy("embed_api_url");
  copy("embed_api_model");
  copy("embed_api_key");
  copy("rerank_api_url");
  copy("rerank_api_model");
  copy("rerank_api_key");
  copy("expand_api_url");
  copy("expand_api_model");
  copy("expand_api_key");
  copy("embed_prompt_format");
  return found ? picked : undefined;
}

/**
 * Build the LLM backend implied by config/env.
 *
 * The fork's remote path (HybridLLM + RemoteLLM) is opt-in via the fork's own
 * remote-embedding config: embed_api_url + embed_api_model from env or YAML
 * (remoteConfigFromEnv). When configured, a HybridLLM keeps local
 * generation/tokenization/fallback behavior while routing remote-capable
 * operations through the OpenAI-compatible API; RemoteLLM's embedder is
 * upstream's RemoteEmbedder, fed the canonical URI from resolveRemoteEmbedUri.
 *
 * A bare models.embed http URI is NOT routed through here. It stays on
 * LlamaCpp's native RemoteEmbedder path (LlamaCpp receives it as embedModel +
 * embedOptions), which is what upstream's remote-embed tests exercise: those
 * tests forbid the local tokenizer, and HybridLLM.truncateForEmbed always
 * invokes it. Routing a bare models.embed URI through HybridLLM would therefore
 * break that path, so the fork's remote path is gated on embed_api_* instead.
 */
export function createConfiguredLLM(
  models?: ModelsConfig,
  localConfig: LlamaCppConfig = {},
): LLM {
  const remoteConfig = remoteConfigFromEnv(models);
  const local = new LlamaCpp(localConfig);
  if (!remoteConfig) return local;

  // Fork remote path is active. Pick the embed endpoint: a models.embed http
  // URI (upstream-native) wins; otherwise the resolver synthesizes the same
  // url#model that remoteConfigFromEnv already read from env/YAML.
  let config: RemoteLLMConfig = remoteConfig;
  const embedUri = resolveRemoteEmbedUri(models);
  if (embedUri) {
    const { apiBase, modelId } = parseRemoteEmbedUri(embedUri);
    config = { ...remoteConfig, embedApiUrl: apiBase, embedApiModel: modelId };
  }
  return new HybridLLM(new RemoteLLM(config), local);
}