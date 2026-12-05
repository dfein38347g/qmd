import type { ModelsConfig } from "./collections.js";
import { HybridLLM } from "./hybrid-llm.js";
import { LlamaCpp, type LLM, type LlamaCppConfig } from "./llm.js";
import { RemoteLLM, remoteConfigFromEnv, type RemoteLLMConfig } from "./remote-llm.js";
import { isRemoteEmbedModel, parseRemoteEmbedUri } from "./remote-embed.js";

/**
 * Resolve the ONE canonical remote-embed URI for the embed path.
 *
 * Precedence (highest first):
 * 1. models.embed set to an http[s]://...#model-id URI (upstream-native form)
 *    → used directly.
 * 2. QMD_EMBED_API_URL + QMD_EMBED_API_MODEL env → `${url}#${model}`.
 * 3. YAML models.embed_api_url + embed_api_model → same synthesis.
 * 4. Nothing → null (local-only backend).
 *
 * Fail-fast on half-configured remote embedding matches remoteConfigFromEnv:
 * a URL without a model (or vice versa) would otherwise silently install the
 * local backend and skip the remote pre-flight probe, so indexing would run
 * on the wrong embeddings.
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
 * Build the LLM backend implied by config/env.
 *
 * Remote embedding is opt-in via resolveRemoteEmbedUri()/remoteConfigFromEnv().
 * When configured, a HybridLLM keeps local generation/tokenization/fallback
 * behavior while routing remote-capable operations through the OpenAI-compatible
 * API. The embed endpoint comes from the bridged URI (upstream's RemoteEmbedder
 * form); rerank/expand keep the fork's HTTP configuration.
 */
export function createConfiguredLLM(
  models?: ModelsConfig,
  localConfig: LlamaCppConfig = {},
): LLM {
  const embedUri = resolveRemoteEmbedUri(models);
  const local = new LlamaCpp(localConfig);
  if (!embedUri) return local;

  const { apiBase, modelId } = parseRemoteEmbedUri(embedUri);
  // Read the rest of the remote settings (rerank/expand endpoints, timeouts,
  // keys). Null when only a models.embed URI is configured; the embed endpoint
  // always comes from the bridged URI regardless of precedence.
  const remoteConfig = remoteConfigFromEnv(models);
  const config: RemoteLLMConfig = {
    ...(remoteConfig ?? ({} as RemoteLLMConfig)),
    embedApiUrl: apiBase,
    embedApiModel: modelId,
  };
  return new HybridLLM(new RemoteLLM(config), local);
}