/**
 * Tests for RemoteLLM and HybridLLM
 *
 * Uses a local HTTP server to mock OpenAI-compatible endpoints.
 */

import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from "vitest";
import { createServer, type Server, type IncomingMessage, type ServerResponse } from "http";
import { createConfiguredLLM, resolveRemoteEmbedUri, forkRemoteConfigKeys } from "../src/configured-llm.js";
import { RemoteLLM, remoteConfigFromEnv, type RemoteLLMConfig } from "../src/remote-llm.js";
import { HybridLLM } from "../src/hybrid-llm.js";
import { RemoteEmbedder } from "../src/remote-embed.js";
import { postModelJson } from "../src/remote-http.js";
import { isRemoteModel, formatQueryForEmbedding, formatDocForEmbedding, getDefaultLLM, setDefaultLLM, LlamaCpp, resolveEmbedContextSize, resolveEmbedPromptFormat, resetEmbedPromptFormatCacheForTest } from "../src/llm.js";
import type { LLM, EmbeddingResult, RerankResult, Queryable, GenerateResult, ModelInfo } from "../src/llm.js";

// =============================================================================
// Mock HTTP server
// =============================================================================

type MockHandler = (req: IncomingMessage, body: string) => { status: number; body: any };

let server: Server;
let serverPort: number;
let mockHandler: MockHandler;

function setMockHandler(handler: MockHandler) {
  mockHandler = handler;
}

beforeAll(async () => {
  server = createServer(async (req: IncomingMessage, res: ServerResponse) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) {
      chunks.push(chunk as Buffer);
    }
    const body = Buffer.concat(chunks).toString();

    try {
      const result = mockHandler(req, body);
      // OpenAI-compatible servers echo the requested model in embeddings
      // responses. RemoteEmbedder validates body.model against the configured
      // model id, so the mock must echo it. Only embeddings responses (those
      // carrying a `data` array) are touched; rerank (`results`) and expand
      // (`choices`) bodies pass through unchanged.
      if (
        result.body && typeof result.body === "object" && !Array.isArray(result.body)
        && Array.isArray((result.body as any).data)
        && (result.body as any).model === undefined
      ) {
        try {
          const requestJson = JSON.parse(body);
          if (requestJson && typeof requestJson.model === "string") {
            (result.body as any).model = requestJson.model;
          }
        } catch {
          // Non-JSON request body; leave the response unchanged.
        }
      }
      res.writeHead(result.status, { "Content-Type": "application/json" });
      res.end(JSON.stringify(result.body));
    } catch (err: any) {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: err.message }));
    }
  });

  await new Promise<void>((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      if (typeof addr === "object" && addr) {
        serverPort = addr.port;
      }
      resolve();
    });
  });
});

afterAll(() => {
  server.close();
});

function baseUrl(): string {
  return `http://127.0.0.1:${serverPort}/v1`;
}

function createRemoteLLM(overrides?: Partial<RemoteLLMConfig>): RemoteLLM {
  return new RemoteLLM({
    embedApiUrl: baseUrl(),
    embedApiModel: "test-model",
    ...overrides,
  });
}

function withRemoteEnvCleared<T>(fn: () => T): T {
  const saved: Record<string, string | undefined> = {};
  for (const key of Object.keys(process.env)) {
    if (key.startsWith("QMD_") && key.includes("API")) {
      saved[key] = process.env[key];
      delete process.env[key];
    }
  }
  try {
    return fn();
  } finally {
    for (const [key, value] of Object.entries(saved)) {
      if (value !== undefined) process.env[key] = value;
    }
  }
}

/**
 * Hermetic env isolation for the remote-embed migration tests: clears every
 * QMD_*API* variable (including QMD_EMBED_API_KEY), applies `vars`, runs fn,
 * then restores the host state. Awaited so async fns finish before restore.
 */
async function withQmdEnv<T>(vars: Record<string, string | undefined>, fn: () => T): Promise<T> {
  const saved: Record<string, string | undefined> = {};
  for (const key of Object.keys(process.env)) {
    if (key.startsWith("QMD_") && key.includes("API")) {
      saved[key] = process.env[key];
      delete process.env[key];
    }
  }
  for (const [key, value] of Object.entries(vars)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  try {
    return await fn();
  } finally {
    for (const key of Object.keys(process.env)) {
      if (key.startsWith("QMD_") && key.includes("API")) delete process.env[key];
    }
    for (const [key, value] of Object.entries(saved)) {
      if (value !== undefined) process.env[key] = value;
    }
  }
}

/** Reserve an ephemeral port, then release it so connections are refused. */
function reserveClosedPort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (typeof addr !== "object" || addr === null) {
        reject(new Error("could not determine port"));
        return;
      }
      const { port } = addr;
      srv.close(() => resolve(port));
    });
  });
}

/** Minimal local LLM stand-in for HybridLLM composition (generation/tokenizer side). */
function createMockLocalLLM(): LLM {
  const localTokens = [1, 2, 3] as any;
  return {
    embedModelName: "local-model",
    generateModelName: "local-generate-model",
    rerankModelName: "local-rerank-model",
    embed: async () => ({ embedding: [0.5], model: "local-model" }),
    embedBatch: async (texts) => texts.map(() => ({ embedding: [0.5], model: "local-model" })),
    generate: async () => ({ text: "expanded", model: "local-model", done: true }),
    modelExists: async (model) => ({ name: model, exists: true }),
    expandQuery: async () => [{ type: "lex" as const, text: "expanded query" }],
    rerank: async (_query, documents) => ({
      results: documents.map((doc, index) => ({ file: doc.file, score: 0.42, index })),
      model: "local-rerank-model",
    }),
    tokenize: async () => localTokens,
    detokenize: async () => "detokenized",
    dispose: async () => {},
  };
}

// =============================================================================
// RemoteLLM Tests
// =============================================================================

describe("RemoteLLM", () => {
  describe("embed", () => {
    it("should embed a single text", async () => {
      setMockHandler((req, body) => {
        const parsed = JSON.parse(body);
        expect(parsed.model).toBe("test-model");
        expect(parsed.input).toEqual(["hello world"]);
        return {
          status: 200,
          body: {
            data: [{ embedding: [0.1, 0.2, 0.3], index: 0 }],
          },
        };
      });

      const llm = createRemoteLLM();
      const result = await llm.embed("hello world");
      expect(result).not.toBeNull();
      expect(result!.embedding).toEqual([0.1, 0.2, 0.3]);
      expect(result!.model).toBe("test-model");
    });

    it("should embed a batch of texts", async () => {
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        return {
          status: 200,
          body: {
            // Integer markers keep every vector non-zero (RemoteEmbedder
            // rejects all-zero embeddings) and exactly representable, so
            // toEqual comparisons are not subject to float artifacts.
            data: parsed.input.map((text: string, i: number) => ({
              embedding: [i + 1, i + 2],
              index: i,
            })),
          },
        };
      });

      const llm = createRemoteLLM();
      const results = await llm.embedBatch(["text1", "text2", "text3"]);
      expect(results).toHaveLength(3);
      expect(results[0]!.embedding).toEqual([1, 2]);
      expect(results[2]!.embedding).toEqual([3, 4]);
    });

    it("should return empty array for empty input", async () => {
      const llm = createRemoteLLM();
      const results = await llm.embedBatch([]);
      expect(results).toEqual([]);
    });

    it("should split large batches", async () => {
      const requestBodies: string[][] = [];
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        requestBodies.push(parsed.input);
        return {
          status: 200,
          body: {
            data: parsed.input.map((_: string, i: number) => ({
              embedding: [1.0],
              index: i,
            })),
          },
        };
      });

      const llm = createRemoteLLM({ maxBatchSize: 2 });
      const texts = ["a", "b", "c", "d", "e"];
      const results = await llm.embedBatch(texts);

      expect(results).toHaveLength(5);
      // Should have made 3 requests: [a,b], [c,d], [e]
      expect(requestBodies).toHaveLength(3);
      expect(requestBodies[0]).toEqual(["a", "b"]);
      expect(requestBodies[1]).toEqual(["c", "d"]);
      expect(requestBodies[2]).toEqual(["e"]);
    });

    it("should sort response by index", async () => {
      setMockHandler(() => ({
        status: 200,
        body: {
          // Return in reverse order
          data: [
            { embedding: [0.3], index: 2 },
            { embedding: [0.1], index: 0 },
            { embedding: [0.2], index: 1 },
          ],
        },
      }));

      const llm = createRemoteLLM();
      const results = await llm.embedBatch(["a", "b", "c"]);
      expect(results[0]!.embedding).toEqual([0.1]);
      expect(results[1]!.embedding).toEqual([0.2]);
      expect(results[2]!.embedding).toEqual([0.3]);
    });
  });

  describe("auth", () => {
    it("sends the Authorization header from QMD_EMBED_API_KEY when a key is configured", async () => {
      let authHeader: string | undefined;
      setMockHandler((req) => {
        authHeader = req.headers["authorization"] as string;
        return {
          status: 200,
          body: { model: "test-model", data: [{ embedding: [1.0], index: 0 }] },
        };
      });

      // Upstream's security model keeps the credential an env-var NAME
      // reference: the embed header value must come from QMD_EMBED_API_KEY,
      // not from the config value (which may originate from YAML).
      await withQmdEnv({ QMD_EMBED_API_KEY: "env-key-123" }, async () => {
        const llm = createRemoteLLM({ embedApiKey: "config-value-not-used-for-embed" });
        await llm.embed("test");
      });
      expect(authHeader).toBe("Bearer env-key-123");
    });

    it("should not send Authorization header when no key", async () => {
      let authHeader: string | undefined;
      setMockHandler((req) => {
        authHeader = req.headers["authorization"] as string;
        return {
          status: 200,
          body: { model: "test-model", data: [{ embedding: [1.0], index: 0 }] },
        };
      });

      await withQmdEnv({}, async () => {
        const llm = createRemoteLLM();
        await llm.embed("test");
      });
      expect(authHeader).toBeUndefined();
    });
  });

  describe("dimension validation", () => {
    it("should reject dimension mismatch after first response", async () => {
      let callCount = 0;
      setMockHandler(() => {
        callCount++;
        const dim = callCount === 1 ? [1.0, 2.0, 3.0] : [1.0, 2.0];
        return {
          status: 200,
          body: { data: [{ embedding: dim, index: 0 }] },
        };
      });

      const llm = createRemoteLLM();
      // First call succeeds and locks dimensions to 3
      await llm.embed("first");
      // Second call should fail because dimensions changed
      await expect(llm.embed("second")).rejects.toThrow("dimension mismatch");
    });
  });

  describe("error handling", () => {
    it("should throw on HTTP error", async () => {
      setMockHandler(() => ({
        status: 500,
        body: { error: "Internal server error" },
      }));

      const llm = createRemoteLLM();
      // RemoteEmbedder routes through upstream's postModelJson, which
      // deliberately does not leak status codes or response text; every
      // transport/HTTP failure surfaces as this single message.
      await expect(llm.embed("test")).rejects.toThrow("Remote model request failed");
    });

    it("should open circuit breaker after failures", async () => {
      setMockHandler(() => ({
        status: 500,
        body: { error: "down" },
      }));

      const llm = createRemoteLLM();
      // Fail 3 times to trip the breaker
      for (let i = 0; i < 3; i++) {
        await expect(llm.embed("test")).rejects.toThrow();
      }
      // Next call should fail immediately with circuit breaker message
      await expect(llm.embed("test")).rejects.toThrow("circuit breaker");
    });
  });

  describe("rerank", () => {
    it("sigmoid-normalizes logit-style rerank scores", async () => {
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        expect(parsed.model).toBe("rerank-model");
        expect(parsed.query).toBe("test query");
        expect(parsed.documents).toEqual(["doc A text", "doc B text"]);
        return {
          status: 200,
          body: {
            results: [
              { index: 1, relevance_score: 2.0 },   // log-odds (outside [0,1])
              { index: 0, relevance_score: -1.0 },
            ],
          },
        };
      });

      const llm = createRemoteLLM({ rerankApiModel: "rerank-model" });
      const result = await llm.rerank(
        "test query",
        [
          { file: "a.md", text: "doc A text" },
          { file: "b.md", text: "doc B text" },
        ]
      );

      // Scores fall outside [0,1] (log-odds), so they're mapped to a 0..1
      // probability via σ(x)=1/(1+e^-x). σ(2.0)≈0.881, σ(-1.0)≈0.269. Ordering
      // (monotonic) is preserved.
      expect(result.model).toBe("rerank-model");
      expect(result.results).toHaveLength(2);
      const bScore = result.results.find(r => r.file === "b.md")!.score;
      const aScore = result.results.find(r => r.file === "a.md")!.score;
      expect(bScore).toBeCloseTo(1 / (1 + Math.exp(-2.0)), 10);
      expect(aScore).toBeCloseTo(1 / (1 + Math.exp(1.0)), 10); // σ(-1.0)
      expect(bScore).toBeGreaterThan(aScore);
    });

    it("preserves rerank scores already in [0,1] (no sigmoid distortion)", async () => {
      // Cohere/Voyage-style rerankers return probabilities in [0,1] already;
      // applying sigmoid would compress them (0.9→0.71) and skew min-score
      // filtering, so in-range scores must pass through unchanged.
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        return {
          status: 200,
          body: {
            results: [
              { index: 0, relevance_score: 0.9 },
              { index: 1, relevance_score: 0.2 },
            ],
          },
        };
      });

      const llm = createRemoteLLM({ rerankApiModel: "rerank-model" });
      const result = await llm.rerank("q", [
        { file: "a.md", text: "doc a" },
        { file: "b.md", text: "doc b" },
      ]);
      expect(result.results.find(r => r.file === "a.md")!.score).toBe(0.9);
      expect(result.results.find(r => r.file === "b.md")!.score).toBe(0.2);
    });

    it("recovers from an oversized rerank batch by splitting", async () => {
      // log-odds keyed by document text; the server rejects any multi-document
      // batch as "too large", forcing recursive bisection down to single docs.
      const scores: Record<string, number> = {
        "doc a": 0.5, "doc b": 1.5, "doc c": -0.5, "doc d": 2.5,
      };
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        if (parsed.documents.length > 1) {
          return { status: 413, body: { error: "input is too large to process" } };
        }
        return {
          status: 200,
          body: { results: [{ index: 0, relevance_score: scores[parsed.documents[0]] }] },
        };
      });

      const llm = createRemoteLLM({ rerankApiModel: "rerank-model" });
      const result = await llm.rerank("q", [
        { file: "a.md", text: "doc a" },
        { file: "b.md", text: "doc b" },
        { file: "c.md", text: "doc c" },
        { file: "d.md", text: "doc d" },
      ]);

      // Every document is scored, response indices remap back to the original
      // positions, and results come back sorted by normalized score descending.
      expect(result.results).toHaveLength(4);
      expect(result.results.map(r => r.file)).toEqual(["d.md", "b.md", "a.md", "c.md"]);
      const byFile = Object.fromEntries(result.results.map(r => [r.file, r.index]));
      expect(byFile["a.md"]).toBe(0);
      expect(byFile["d.md"]).toBe(3);
      expect(result.results[0].score).toBeCloseTo(1 / (1 + Math.exp(-2.5)), 10);
    });

    it("recovers from a single oversized document by truncating", async () => {
      // The server rejects any request whose document exceeds 64 chars, forcing
      // halve-truncation of the single oversized doc until it fits.
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        const longest = Math.max(...parsed.documents.map((d: string) => d.length));
        if (longest > 64) {
          return { status: 400, body: { error: "input too long" } };
        }
        return {
          status: 200,
          body: { results: parsed.documents.map((_: string, i: number) => ({ index: i, relevance_score: 2.0 })) },
        };
      });

      const llm = createRemoteLLM({ rerankApiModel: "rerank-model" });
      const result = await llm.rerank("q", [{ file: "big.md", text: "x".repeat(500) }]);
      expect(result.results).toHaveLength(1);
      expect(result.results[0].file).toBe("big.md");
      expect(result.results[0].score).toBeCloseTo(1 / (1 + Math.exp(-2.0)), 10); // σ(2.0)
    });

    it("should throw when rerankApiModel not configured", async () => {
      const llm = createRemoteLLM();
      await expect(
        llm.rerank("query", [{ file: "a.md", text: "text" }])
      ).rejects.toThrow("rerankApiModel");
    });
  });

  describe("unsupported operations", () => {
    it("should throw on generate", async () => {
      const llm = createRemoteLLM();
      await expect(llm.generate("prompt")).rejects.toThrow("does not support text generation");
    });

    it("should expand queries through chat completions when configured", async () => {
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        expect(parsed.model).toBe("remote-chat");
        expect(parsed.messages.at(-1).content).toContain("search docs");
        return {
          status: 200,
          body: {
            choices: [{
              message: {
                content: [
                  "lex: search docs keywords",
                  "vec: semantic search docs",
                  "hyde: Information about search docs",
                ].join("\n"),
              },
            }],
          },
        };
      });

      const llm = createRemoteLLM({ expandApiModel: "remote-chat" });
      const result = await llm.expandQuery("search docs");
      expect(result).toEqual([
        { type: "lex", text: "search docs keywords" },
        { type: "vec", text: "semantic search docs" },
        { type: "hyde", text: "Information about search docs" },
      ]);
    });

    it("opens an independent circuit breaker after repeated expansion failures", async () => {
      let requestCount = 0;
      setMockHandler(() => {
        requestCount++;
        return {
          status: 500,
          body: { error: "chat down" },
        };
      });

      const llm = createRemoteLLM({ expandApiModel: "remote-chat" });
      for (let i = 0; i < 3; i++) {
        await expect(llm.expandQuery("test query")).rejects.toThrow("500");
      }

      await expect(llm.expandQuery("test query")).rejects.toThrow("circuit breaker");
      expect(requestCount).toBe(3);

      setMockHandler((req) => {
        expect(req.url).toContain("/embeddings");
        return {
          status: 200,
          body: { data: [{ embedding: [0.4], index: 0 }] },
        };
      });

      const embedResult = await llm.embed("embed still works");
      expect(embedResult?.embedding).toEqual([0.4]);
    });

    it("treats unparseable expansion responses as failures", async () => {
      let requestCount = 0;
      setMockHandler(() => {
        requestCount++;
        return {
          status: 200,
          body: {
            choices: [{
              message: {
                content: "I cannot help with that.",
              },
            }],
          },
        };
      });

      const llm = createRemoteLLM({ expandApiModel: "remote-chat" });
      for (let i = 0; i < 3; i++) {
        await expect(llm.expandQuery("test query")).rejects.toThrow("no parseable");
      }

      await expect(llm.expandQuery("test query")).rejects.toThrow("circuit breaker");
      expect(requestCount).toBe(3);
    });

    it("should fall back to the default expansion triple when no expand model is configured", async () => {
      // RemoteLLM.expandQuery now implements query expansion via chat
      // completions. When no expand model is configured it returns the same
      // lex/vec/hyde fallback that LocalLLM produces, rather than throwing.
      const llm = createRemoteLLM();
      const result = await llm.expandQuery("query");
      expect(result).toEqual([
        { type: "hyde", text: "Information about query" },
        { type: "lex", text: "query" },
        { type: "vec", text: "query" },
      ]);
    });
  });
});

// =============================================================================
// HybridLLM Tests
// =============================================================================

describe("HybridLLM", () => {
  it("should route embed to remote", async () => {
    setMockHandler(() => ({
      status: 200,
      body: { data: [{ embedding: [0.9], index: 0 }] },
    }));

    const remote = createRemoteLLM();
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    const result = await hybrid.embed("test");
    // Should come from remote (0.9), not local (0.5)
    expect(result!.embedding).toEqual([0.9]);
  });

  it("should route embedBatch to remote", async () => {
    setMockHandler((_req, body) => {
      const parsed = JSON.parse(body);
      return {
        status: 200,
        body: {
          data: parsed.input.map((_: string, i: number) => ({
            embedding: [0.9 + i * 0.01],
            index: i,
          })),
        },
      };
    });

    const remote = createRemoteLLM();
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    const results = await hybrid.embedBatch(["a", "b"]);
    expect(results[0]!.embedding).toEqual([0.9]);
    expect(results[1]!.embedding).toEqual([0.91]);
  });

  it("should route generate to local", async () => {
    const local = createMockLocalLLM();
    const remote = createRemoteLLM();
    const hybrid = new HybridLLM(remote, local);

    const result = await hybrid.generate("prompt");
    expect(result!.text).toBe("expanded");
    expect(result!.model).toBe("local-model");
  });

  it("should route expandQuery to local", async () => {
    const local = createMockLocalLLM();
    const remote = createRemoteLLM();
    const hybrid = new HybridLLM(remote, local);

    const result = await hybrid.expandQuery("test query");
    expect(result[0]!.text).toBe("expanded query");
  });

  it("rejects instead of falling back to the local reranker when remote rerank fails", async () => {
    // Previously this returned the local cross-encoder's scores. Rerank no longer
    // falls back: a remote outage must not silently change which documents come
    // back, so the underlying remote error propagates to the caller.
    setMockHandler(() => ({
      status: 500,
      body: { error: "rerank down" },
    }));

    const remote = createRemoteLLM({ rerankApiModel: "remote-rerank" });
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    await expect(
      hybrid.rerank("query", [{ file: "doc.md", text: "doc text" }]),
    ).rejects.toThrow("Rerank API returned 500");
  });

  it("rejects instead of falling back to the local reranker when remote rerank is not configured", async () => {
    // supportsRerank === false used to route to local.rerank. Same reasoning as
    // the remote-failure case: the model must not be swapped behind the caller's
    // back, so the misconfiguration surfaces as an error instead.
    const remote = createRemoteLLM();
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    await expect(
      hybrid.rerank("query", [{ file: "doc.md", text: "doc text" }]),
    ).rejects.toThrow("Remote rerank is not configured");
  });

  it("falls back to local expansion when configured remote expansion fails", async () => {
    setMockHandler(() => ({
      status: 500,
      body: { error: "chat down" },
    }));

    const remote = createRemoteLLM({ expandApiModel: "remote-chat" });
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    const result = await hybrid.expandQuery("test query");
    expect(result).toEqual([{ type: "lex", text: "expanded query" }]);
  });

  it("falls back to local expansion when configured remote expansion is unparseable", async () => {
    setMockHandler(() => ({
      status: 200,
      body: {
        choices: [{
          message: {
            content: "Here are some ideas without the required prefixes.",
          },
        }],
      },
    }));

    const remote = createRemoteLLM({ expandApiModel: "remote-chat" });
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    const result = await hybrid.expandQuery("test query");
    expect(result).toEqual([{ type: "lex", text: "expanded query" }]);
  });

  it("should use remote embedModelName", async () => {
    const remote = createRemoteLLM({ embedApiModel: "BAAI/bge-m3" });
    const local = createMockLocalLLM();
    const hybrid = new HybridLLM(remote, local);

    expect(hybrid.embedModelName).toBe("BAAI/bge-m3");
  });

  it("should use remote expandModelName only when remote expansion is configured", async () => {
    const local = createMockLocalLLM();

    const embedOnlyHybrid = new HybridLLM(createRemoteLLM(), local);
    expect(embedOnlyHybrid.expandModelName).toBe("local-generate-model");

    const remoteExpandHybrid = new HybridLLM(
      createRemoteLLM({ expandApiModel: "remote-chat" }),
      local,
    );
    expect(remoteExpandHybrid.expandModelName).toBe("remote-chat");
  });

  it("should truncate oversized text before embedding via remote", async () => {
    process.env.QMD_EMBED_CONTEXT_SIZE = "3";
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      let receivedInput: string[] = [];
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        receivedInput = parsed.input;
        return {
          status: 200,
          body: { data: [{ embedding: [0.9], index: 0 }] },
        };
      });

      const localTokens = Array.from({ length: 10 }, (_, i) => i + 1) as any;
      const local: LLM = {
        embedModelName: "local-model",
        generateModelName: "local-generate-model",
        rerankModelName: "local-rerank-model",
        embed: async () => ({ embedding: [0.5], model: "local-model" }),
        embedBatch: async (texts) => texts.map(() => ({ embedding: [0.5], model: "local-model" })),
        generate: async () => ({ text: "expanded", model: "local-model", done: true }),
        modelExists: async (model) => ({ name: model, exists: true }),
        expandQuery: async () => [{ type: "lex" as const, text: "expanded query" }],
        rerank: async (_query, documents) => ({
          results: documents.map((doc, index) => ({ file: doc.file, score: 0.42, index })),
          model: "local-rerank-model",
        }),
        tokenize: async () => localTokens,
        detokenize: async () => "truncated-text",
        dispose: async () => {},
      };

      const remote = createRemoteLLM();
      const hybrid = new HybridLLM(remote, local);

      await hybrid.embed("this is a very long text that should be truncated");
      expect(receivedInput).toEqual(["truncated-text"]);
      expect(warnSpy).toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
      delete process.env.QMD_EMBED_CONTEXT_SIZE;
    }
  });

  it("should truncate oversized texts before batch embedding via remote", async () => {
    process.env.QMD_EMBED_CONTEXT_SIZE = "3";
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      let receivedInputs: string[][] = [];
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        receivedInputs.push(parsed.input);
        return {
          status: 200,
          body: {
            data: parsed.input.map((_: string, i: number) => ({
              embedding: [0.9 + i * 0.01],
              index: i,
            })),
          },
        };
      });

      const localTokens = Array.from({ length: 10 }, (_, i) => i + 1) as any;
      const local: LLM = {
        embedModelName: "local-model",
        generateModelName: "local-generate-model",
        rerankModelName: "local-rerank-model",
        embed: async () => ({ embedding: [0.5], model: "local-model" }),
        embedBatch: async (texts) => texts.map(() => ({ embedding: [0.5], model: "local-model" })),
        generate: async () => ({ text: "expanded", model: "local-model", done: true }),
        modelExists: async (model) => ({ name: model, exists: true }),
        expandQuery: async () => [{ type: "lex" as const, text: "expanded query" }],
        rerank: async (_query, documents) => ({
          results: documents.map((doc, index) => ({ file: doc.file, score: 0.42, index })),
          model: "local-rerank-model",
        }),
        tokenize: async () => localTokens,
        detokenize: async () => "truncated-text",
        dispose: async () => {},
      };

      const remote = createRemoteLLM();
      const hybrid = new HybridLLM(remote, local);

      await hybrid.embedBatch(["long text 1", "long text 2"]);
      expect(receivedInputs).toHaveLength(1);
      expect(receivedInputs[0]).toEqual(["truncated-text", "truncated-text"]);
      expect(warnSpy).toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
      delete process.env.QMD_EMBED_CONTEXT_SIZE;
    }
  });

  it("should not truncate text within context limit", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      let receivedInput: string[] = [];
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        receivedInput = parsed.input;
        return {
          status: 200,
          body: { data: [{ embedding: [0.9], index: 0 }] },
        };
      });

      const remote = createRemoteLLM();
      const local = createMockLocalLLM();
      const hybrid = new HybridLLM(remote, local);

      await hybrid.embed("short text");
      expect(receivedInput).toEqual(["short text"]);
      expect(warnSpy).not.toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
    }
  });

  describe("truncateForEmbed", () => {
    function createTruncatableLocalLLM(tokenLength: number): LLM {
      return {
        embedModelName: "local-model",
        generateModelName: "local-generate-model",
        rerankModelName: "local-rerank-model",
        embed: async () => ({ embedding: [0.5], model: "local-model" }),
        embedBatch: async (texts) => texts.map(() => ({ embedding: [0.5], model: "local-model" })),
        generate: async () => ({ text: "expanded", model: "local-model", done: true }),
        modelExists: async (model) => ({ name: model, exists: true }),
        expandQuery: async () => [{ type: "lex" as const, text: "expanded query" }],
        rerank: async (_query, documents) => ({
          results: documents.map((doc, index) => ({ file: doc.file, score: 0.42, index })),
          model: "local-rerank-model",
        }),
        tokenize: async (text: string) => {
          // Produce tokens proportional to text length, plus a configurable extra
          const length = text.length;
          const baseTokens = Math.ceil(length / 3);
          return new Array(baseTokens + tokenLength).fill(1) as any;
        },
        detokenize: async (tokens: readonly number[]) => {
          // Produce a shorter text than original to simulate truncation
          return `truncated(${tokens.length} tokens)`;
        },
        dispose: async () => {},
      };
    }

    it("passes short text through without truncation", async () => {
      let receivedInput: string[] = [];
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        receivedInput = parsed.input;
        return {
          status: 200,
          body: { data: [{ embedding: [0.9], index: 0 }] },
        };
      });

      const remote = createRemoteLLM();
      // Local tokenizer returns length-based tokens that are well under 2048
      const local = createTruncatableLocalLLM(0);
      const hybrid = new HybridLLM(remote, local);

      const result = await hybrid.embed("short text");
      // Remote returns 0.9 — if truncation didn't change the text, the mock
      // handler received the original "short text" and returned [0.9]
      expect(receivedInput).toEqual(["short text"]);
      expect(result!.embedding).toEqual([0.9]);
    });

    it("truncates long text before sending to remote", async () => {
      const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
      try {
        let receivedText = "";
        setMockHandler((_req, body) => {
          const parsed = JSON.parse(body);
          receivedText = parsed.input[0];
          return {
            status: 200,
            body: { data: [{ embedding: [0.8], index: 0 }] },
          };
        });

        const remote = createRemoteLLM();
        // Local tokenizer returns length-based tokens + 3000 extra, > 2048
        const local = createTruncatableLocalLLM(3000);
        const hybrid = new HybridLLM(remote, local);

        await hybrid.embed("a".repeat(100));
        // The text should have been truncated — detokenize produces
        // "truncated(N tokens)" format
        expect(receivedText).toMatch(/^truncated\(/);
      } finally {
        warnSpy.mockRestore();
      }
    });

    it("passes text through unchanged in embedBatch when under limit", async () => {
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        return {
          status: 200,
          body: {
            data: parsed.input.map((_: string, i: number) => ({
              embedding: [0.9 + i * 0.01],
              index: i,
            })),
          },
        };
      });

      const remote = createRemoteLLM();
      const local = createTruncatableLocalLLM(0);
      const hybrid = new HybridLLM(remote, local);

      const results = await hybrid.embedBatch(["a", "b"]);
      expect(results[0]!.embedding).toEqual([0.9]);
      expect(results[1]!.embedding).toEqual([0.91]);
    });

    it("truncates oversized texts in embedBatch", async () => {
      const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
      try {
        const receivedTexts: string[] = [];
        setMockHandler((_req, body) => {
          const parsed = JSON.parse(body);
          receivedTexts.push(...parsed.input);
          return {
            status: 200,
            body: {
              data: parsed.input.map((_: string, i: number) => ({
                embedding: [0.7 + i * 0.01],
                index: i,
              })),
            },
          };
        });

        const remote = createRemoteLLM();
        const local = createTruncatableLocalLLM(3000);
        const hybrid = new HybridLLM(remote, local);

        const results = await hybrid.embedBatch(["short", "also short"]);
        // Both should have been truncated
        expect(receivedTexts[0]).toMatch(/^truncated\(/);
        expect(receivedTexts[1]).toMatch(/^truncated\(/);
        // But results should still be valid (remote was reached)
        expect(results).toHaveLength(2);
        expect(results[0]).not.toBeNull();
      } finally {
        warnSpy.mockRestore();
      }
    });

    it("returns original text when truncation would produce empty text", async () => {
      const badLocal: LLM = {
        embedModelName: "local-model",
        generateModelName: "local-generate-model",
        rerankModelName: "local-rerank-model",
        embed: async () => ({ embedding: [0.5], model: "local-model" }),
        embedBatch: async (texts) => texts.map(() => ({ embedding: [0.5], model: "local-model" })),
        generate: async () => ({ text: "expanded", model: "local-model", done: true }),
        modelExists: async (model) => ({ name: model, exists: true }),
        expandQuery: async () => [{ type: "lex" as const, text: "expanded query" }],
        rerank: async (_query, documents) => ({
          results: documents.map((doc, index) => ({ file: doc.file, score: 0.42, index })),
          model: "local-rerank-model",
        }),
        tokenize: async () => new Array(5000).fill(1) as any,
        detokenize: async () => "",  // returns empty string
        dispose: async () => {},
      };

      let receivedText = "";
      setMockHandler((_req, body) => {
        const parsed = JSON.parse(body);
        receivedText = parsed.input[0];
        return {
          status: 200,
          body: { data: [{ embedding: [0.9], index: 0 }] },
        };
      });

      const remote = createRemoteLLM();
      const hybrid = new HybridLLM(remote, badLocal);

      await hybrid.embed("some text");
      // Should have sent original text, not empty string
      expect(receivedText).toBe("some text");
    });

    it("respects custom QMD_EMBED_CONTEXT_SIZE for truncation", async () => {
      process.env.QMD_EMBED_CONTEXT_SIZE = "100";
      const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
      try {
        let receivedText = "";
        setMockHandler((_req, body) => {
          const parsed = JSON.parse(body);
          receivedText = parsed.input[0];
          return {
            status: 200,
            body: { data: [{ embedding: [0.6], index: 0 }] },
          };
        });

        const remote = createRemoteLLM();
        // Local tokenizer returns length-based tokens + 0 extra.
        // 303 chars → Math.ceil(303/3) = 101 tokens, exceeds custom limit of 100
        // but well under the default 2048.
        const local = createTruncatableLocalLLM(0);
        const hybrid = new HybridLLM(remote, local);

        await hybrid.embed("a".repeat(303));
        // With QMD_EMBED_CONTEXT_SIZE=100, 101 tokens should be truncated.
        // Under the default 2048 limit, this text would pass through unchanged.
        expect(receivedText).toMatch(/^truncated\(/);
        expect(warnSpy).toHaveBeenCalled();
      } finally {
        warnSpy.mockRestore();
        delete process.env.QMD_EMBED_CONTEXT_SIZE;
      }
    });
  });
});

describe("createConfiguredLLM", () => {
  it("returns local LlamaCpp when remote config is absent", () => {
    const llm = withRemoteEnvCleared(() => createConfiguredLLM(undefined, {
      embedModel: "hf:local/embed.gguf",
      generateModel: "hf:local/generate.gguf",
      rerankModel: "hf:local/rerank.gguf",
    }));

    expect(llm).toBeInstanceOf(LlamaCpp);
    expect(llm.embedModelName).toBe("hf:local/embed.gguf");
  });

  it("returns HybridLLM when remote embedding is configured", () => {
    const llm = withRemoteEnvCleared(() => createConfiguredLLM({
      embed_api_url: baseUrl(),
      embed_api_model: "remote-embed",
      rerank_api_model: "remote-rerank",
      expand_api_model: "remote-chat",
    }));

    expect(llm).toBeInstanceOf(HybridLLM);
    expect(llm.embedModelName).toBe("remote-embed");
    expect(llm.usesRemoteEmbedding).toBe(true);
  });

  it("throws instead of falling back locally when remote config is incomplete", () => {
    expect(() => withRemoteEnvCleared(() => createConfiguredLLM({ embed_api_url: baseUrl() })))
      .toThrow(/incomplete remote embedding/i);
  });
});

// =============================================================================
// Config Tests
// =============================================================================

describe("remoteConfigFromEnv", () => {
  const origEnv = { ...process.env };

  beforeEach(() => {
    // Clear any QMD_ env vars
    for (const key of Object.keys(process.env)) {
      if (key.startsWith("QMD_") && key.includes("API")) {
        delete process.env[key];
      }
    }
  });

  afterAll(() => {
    // Restore original env
    for (const key of Object.keys(process.env)) {
      if (key.startsWith("QMD_") && key.includes("API")) {
        delete process.env[key];
      }
    }
    Object.assign(process.env, origEnv);
  });

  it("should return null when no config", () => {
    expect(remoteConfigFromEnv()).toBeNull();
  });

  it("should parse env vars", () => {
    process.env.QMD_EMBED_API_URL = "http://gpu:8000/v1";
    process.env.QMD_EMBED_API_MODEL = "bge-m3";
    process.env.QMD_EMBED_API_KEY = "secret";

    const config = remoteConfigFromEnv();
    expect(config).not.toBeNull();
    expect(config!.embedApiUrl).toBe("http://gpu:8000/v1");
    expect(config!.embedApiModel).toBe("bge-m3");
    expect(config!.embedApiKey).toBe("secret");
  });

  it("should use YAML config as fallback", () => {
    const config = remoteConfigFromEnv({
      embed_api_url: "http://yaml:8000/v1",
      embed_api_model: "yaml-model",
    });
    expect(config).not.toBeNull();
    expect(config!.embedApiUrl).toBe("http://yaml:8000/v1");
  });

  it("should prefer env vars over YAML", () => {
    process.env.QMD_EMBED_API_URL = "http://env:8000/v1";
    process.env.QMD_EMBED_API_MODEL = "env-model";

    const config = remoteConfigFromEnv({
      embed_api_url: "http://yaml:8000/v1",
      embed_api_model: "yaml-model",
    });
    expect(config!.embedApiUrl).toBe("http://env:8000/v1");
    expect(config!.embedApiModel).toBe("env-model");
  });

  it("throws on incomplete remote config (url without model)", () => {
    // Half-configured remote would otherwise silently install the local backend
    // and skip the remote pre-flight probe — fail fast instead.
    expect(() => remoteConfigFromEnv({ embed_api_url: "http://gpu:8000/v1" }))
      .toThrow(/incomplete remote embedding/i);
  });

  it("throws on incomplete remote config (model without url)", () => {
    expect(() => remoteConfigFromEnv({ embed_api_model: "bge-m3" }))
      .toThrow(/incomplete remote embedding/i);
  });
});

// =============================================================================
// Embedding format tests
// =============================================================================

describe("isRemoteModel", () => {
  it("should detect remote models", () => {
    expect(isRemoteModel("BAAI/bge-m3")).toBe(true);
    expect(isRemoteModel("intfloat/multilingual-e5-large")).toBe(true);
    expect(isRemoteModel("text-embedding-ada-002")).toBe(true);
  });

  it("should detect local models", () => {
    expect(isRemoteModel("hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf")).toBe(false);
    expect(isRemoteModel("/path/to/model.gguf")).toBe(false);
  });
});

describe("formatQueryForEmbedding with remote models", () => {
  // Hermetic: the default (auto) behavior must not depend on the host's
  // ~/.config/qmd/index.yml, which may set embed_prompt_format.
  let savedConfigDir: string | undefined;
  let savedPromptFormat: string | undefined;
  beforeEach(() => {
    savedConfigDir = process.env.QMD_CONFIG_DIR;
    savedPromptFormat = process.env.QMD_EMBED_PROMPT_FORMAT;
    process.env.QMD_CONFIG_DIR = "/nonexistent-qmd-upgrade-test";
    delete process.env.QMD_EMBED_PROMPT_FORMAT;
    resetEmbedPromptFormatCacheForTest();
  });
  afterEach(() => {
    if (savedConfigDir === undefined) delete process.env.QMD_CONFIG_DIR;
    else process.env.QMD_CONFIG_DIR = savedConfigDir;
    if (savedPromptFormat === undefined) delete process.env.QMD_EMBED_PROMPT_FORMAT;
    else process.env.QMD_EMBED_PROMPT_FORMAT = savedPromptFormat;
    resetEmbedPromptFormatCacheForTest();
  });

  it("should return raw query for remote models", () => {
    expect(formatQueryForEmbedding("test query", "BAAI/bge-m3")).toBe("test query");
  });

  it("should add prefix for local nomic models", () => {
    expect(formatQueryForEmbedding("test query", "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf")).toContain("task:");
  });

  it("passes remote text through unchanged under the default (auto)", () => {
    expect(formatQueryForEmbedding("test query", "BAAI/bge-m3")).toBe("test query");
  });

  it("applies the embeddinggemma query prefix to a remote model when opted in", () => {
    expect(
      formatQueryForEmbedding("test query", "BAAI/bge-m3", "embeddinggemma"),
    ).toBe("task: search result | query: test query");
  });

  it("applies the embeddinggemma doc prefix to a remote model when opted in", () => {
    expect(
      formatDocForEmbedding("doc text", "My Title", "BAAI/bge-m3", "embeddinggemma"),
    ).toBe("title: My Title | text: doc text");
  });

  it("uses 'title: none' for a remote doc with no title when opted in", () => {
    expect(
      formatDocForEmbedding("doc text", undefined, "BAAI/bge-m3", "embeddinggemma"),
    ).toBe("title: none | text: doc text");
  });

  it("still passes remote text through under an unrecognised value", () => {
    expect(
      formatQueryForEmbedding("test query", "BAAI/bge-m3", "nonsense" as never),
    ).toBe("test query");
  });
});

describe("formatDocForEmbedding with remote models", () => {
  // Hermetic: same isolation as the query formatter block above.
  let savedConfigDir: string | undefined;
  let savedPromptFormat: string | undefined;
  beforeEach(() => {
    savedConfigDir = process.env.QMD_CONFIG_DIR;
    savedPromptFormat = process.env.QMD_EMBED_PROMPT_FORMAT;
    process.env.QMD_CONFIG_DIR = "/nonexistent-qmd-upgrade-test";
    delete process.env.QMD_EMBED_PROMPT_FORMAT;
    resetEmbedPromptFormatCacheForTest();
  });
  afterEach(() => {
    if (savedConfigDir === undefined) delete process.env.QMD_CONFIG_DIR;
    else process.env.QMD_CONFIG_DIR = savedConfigDir;
    if (savedPromptFormat === undefined) delete process.env.QMD_EMBED_PROMPT_FORMAT;
    else process.env.QMD_EMBED_PROMPT_FORMAT = savedPromptFormat;
    resetEmbedPromptFormatCacheForTest();
  });

  it("should return raw text for remote models", () => {
    expect(formatDocForEmbedding("doc text", undefined, "BAAI/bge-m3")).toBe("doc text");
  });

  it("should include title when provided for remote models", () => {
    expect(formatDocForEmbedding("doc text", "My Title", "BAAI/bge-m3")).toBe("My Title\ndoc text");
  });
});

describe("resolveEmbedPromptFormat precedence", () => {
  // The index.yml path is memoized for the process lifetime, so it is covered
  // by the manual out-of-process check in the task report rather than here.
  // Both tests below short-circuit before the index.yml lookup is consulted.

  it("prefers the env var over the index.yml value", () => {
    const prev = process.env.QMD_EMBED_PROMPT_FORMAT;
    try {
      process.env.QMD_EMBED_PROMPT_FORMAT = "auto";
      expect(resolveEmbedPromptFormat({ embed_prompt_format: "embeddinggemma" })).toBe("auto");
    } finally {
      if (prev === undefined) delete process.env.QMD_EMBED_PROMPT_FORMAT;
      else process.env.QMD_EMBED_PROMPT_FORMAT = prev;
    }
  });

  it("uses an explicitly passed config value", () => {
    const prev = process.env.QMD_EMBED_PROMPT_FORMAT;
    try {
      delete process.env.QMD_EMBED_PROMPT_FORMAT;
      expect(resolveEmbedPromptFormat({ embed_prompt_format: "embeddinggemma" })).toBe("embeddinggemma");
    } finally {
      if (prev === undefined) delete process.env.QMD_EMBED_PROMPT_FORMAT;
      else process.env.QMD_EMBED_PROMPT_FORMAT = prev;
    }
  });
});

describe("resolveEmbedContextSize", () => {
  const origEnv = { ...process.env };

  beforeEach(() => {
    delete process.env.QMD_EMBED_CONTEXT_SIZE;
  });

  afterEach(() => {
    delete process.env.QMD_EMBED_CONTEXT_SIZE;
    if (origEnv.QMD_EMBED_CONTEXT_SIZE !== undefined) {
      process.env.QMD_EMBED_CONTEXT_SIZE = origEnv.QMD_EMBED_CONTEXT_SIZE;
    }
  });

  it("returns 2048 when env var is unset", () => {
    expect(resolveEmbedContextSize()).toBe(2048);
  });

  it("returns parsed value when env var is a positive integer", () => {
    process.env.QMD_EMBED_CONTEXT_SIZE = "4096";
    expect(resolveEmbedContextSize()).toBe(4096);
  });

  it("returns 2048 when env var is not a valid number", () => {
    process.env.QMD_EMBED_CONTEXT_SIZE = "not-a-number";
    expect(resolveEmbedContextSize()).toBe(2048);
  });

  it("returns 2048 when env var is zero or negative", () => {
    process.env.QMD_EMBED_CONTEXT_SIZE = "0";
    expect(resolveEmbedContextSize()).toBe(2048);
    process.env.QMD_EMBED_CONTEXT_SIZE = "-100";
    expect(resolveEmbedContextSize()).toBe(2048);
  });
});

// =============================================================================
// Local-only path (no remote config)
// =============================================================================

describe("Local-only LlamaCpp path", () => {
  afterEach(() => {
    // Reset to default so other tests aren't affected
    setDefaultLLM(null);
  });

  it("getDefaultLLM() returns a LlamaCpp instance when nothing is configured", () => {
    setDefaultLLM(null);
    const llm = getDefaultLLM();
    expect(llm).toBeInstanceOf(LlamaCpp);
  });

  it("LlamaCpp instance satisfies the LLM interface", () => {
    const llm = new LlamaCpp();
    // All LLM interface methods exist
    expect(typeof llm.embed).toBe("function");
    expect(typeof llm.embedBatch).toBe("function");
    expect(typeof llm.generate).toBe("function");
    expect(typeof llm.modelExists).toBe("function");
    expect(typeof llm.expandQuery).toBe("function");
    expect(typeof llm.rerank).toBe("function");
    expect(typeof llm.dispose).toBe("function");
    expect(typeof llm.embedModelName).toBe("string");
  });

  it("LlamaCpp has tokenize method (used by chunkDocumentByTokens duck-typing)", () => {
    const llm = new LlamaCpp();
    expect(typeof llm.tokenize).toBe("function");
  });

  it("setDefaultLLM with LlamaCpp is retrievable via getDefaultLLM", () => {
    const llm = new LlamaCpp();
    setDefaultLLM(llm);
    expect(getDefaultLLM()).toBe(llm);
  });

  it("remoteConfigFromEnv returns null when no env vars or YAML set", () => {
    // Clear any remote env vars
    const saved: Record<string, string | undefined> = {};
    for (const key of ["QMD_EMBED_API_URL", "QMD_EMBED_API_MODEL"]) {
      saved[key] = process.env[key];
      delete process.env[key];
    }
    try {
      expect(remoteConfigFromEnv()).toBeNull();
      expect(remoteConfigFromEnv({})).toBeNull();
      expect(remoteConfigFromEnv({ embed_api_url: undefined })).toBeNull();
    } finally {
      for (const [key, val] of Object.entries(saved)) {
        if (val !== undefined) process.env[key] = val;
      }
    }
  });

  it("formatQueryForEmbedding adds nomic prefix for default local model", () => {
    // Default model is embeddinggemma (hf: URI), should get task prefix
    const formatted = formatQueryForEmbedding("hello");
    expect(formatted).toContain("task:");
    expect(formatted).toContain("hello");
  });

  it("formatDocForEmbedding adds nomic prefix for default local model", () => {
    const formatted = formatDocForEmbedding("doc content", "My Doc");
    expect(formatted).toContain("title: My Doc");
    expect(formatted).toContain("text: doc content");
  });
});

// =============================================================================
// Task A: migration onto upstream's RemoteEmbedder
//   A.1 URI bridge (configured-llm), A.2 embedBatch delegation, A.3 probe
// =============================================================================

describe("resolveRemoteEmbedUri (A.1 resolver)", () => {
  it("returns a models.embed http[s] URI directly", async () => {
    const uri = await withQmdEnv({}, () => resolveRemoteEmbedUri({ embed: `${baseUrl()}#uri-model` }));
    expect(uri).toBe(`${baseUrl()}#uri-model`);
  });

  it("synthesizes url#model from QMD_EMBED_API_URL + QMD_EMBED_API_MODEL", async () => {
    const uri = await withQmdEnv(
      { QMD_EMBED_API_URL: baseUrl(), QMD_EMBED_API_MODEL: "env-model" },
      () => resolveRemoteEmbedUri(),
    );
    expect(uri).toBe(`${baseUrl()}#env-model`);
  });

  it("synthesizes url#model from YAML embed_api_url + embed_api_model", async () => {
    const uri = await withQmdEnv({}, () => resolveRemoteEmbedUri({
      embed_api_url: baseUrl(),
      embed_api_model: "yaml-model",
    }));
    expect(uri).toBe(`${baseUrl()}#yaml-model`);
  });

  it("prefers env over YAML", async () => {
    const uri = await withQmdEnv(
      { QMD_EMBED_API_URL: baseUrl(), QMD_EMBED_API_MODEL: "env-model" },
      () => resolveRemoteEmbedUri({ embed_api_url: baseUrl(), embed_api_model: "yaml-model" }),
    );
    expect(uri).toBe(`${baseUrl()}#env-model`);
  });

  it("ignores a non-http models.embed and falls through to env config", async () => {
    const uri = await withQmdEnv(
      { QMD_EMBED_API_URL: baseUrl(), QMD_EMBED_API_MODEL: "env-model" },
      () => resolveRemoteEmbedUri({ embed: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf" }),
    );
    expect(uri).toBe(`${baseUrl()}#env-model`);
  });

  it("returns null when nothing remote is configured", async () => {
    const uri = await withQmdEnv({}, () => resolveRemoteEmbedUri());
    expect(uri).toBeNull();
  });

  it("throws when url is set without model", async () => {
    await expect(withQmdEnv({ QMD_EMBED_API_URL: baseUrl() }, () => resolveRemoteEmbedUri()))
      .rejects.toThrow(/incomplete remote embedding/i);
  });

  it("throws when model is set without url", async () => {
    await expect(withQmdEnv({ QMD_EMBED_API_MODEL: "bge-m3" }, () => resolveRemoteEmbedUri()))
      .rejects.toThrow(/incomplete remote embedding/i);
  });
});

describe("createConfiguredLLM — fork remote path (A.1)", () => {
  it("builds HybridLLM(RemoteLLM) when embed_api_url+model are configured", async () => {
    const llm = await withQmdEnv({}, () => createConfiguredLLM({
      embed_api_url: baseUrl(),
      embed_api_model: "yaml-embed",
    }));
    expect(llm).toBeInstanceOf(HybridLLM);
    expect(llm.embedModelName).toBe("yaml-embed");
    expect(llm.usesRemoteEmbedding).toBe(true);
  });

  it("a models.embed http URI overrides the embed endpoint when the fork path is active", async () => {
    const llm = await withQmdEnv(
      { QMD_EMBED_API_URL: baseUrl(), QMD_EMBED_API_MODEL: "env-model" },
      () => createConfiguredLLM({ embed: `${baseUrl()}#uri-model` }),
    );
    expect(llm).toBeInstanceOf(HybridLLM);
    // Ruling: the vector tag is the plain configured model name, never the
    // remote-openai:<sha256> identity RemoteEmbedder computes internally.
    expect(llm.embedModelName).toBe("uri-model");
  });

  it("leaves a bare models.embed http URI to LlamaCpp's native RemoteEmbedder path", async () => {
    // Deliberate deviation from a literal reading of A.1 precedence #1: a bare
    // models.embed URI (no embed_api_*) is NOT routed through HybridLLM.
    // HybridLLM.truncateForEmbed requires the local tokenizer, which upstream's
    // remote-embed tests forbid; LlamaCpp's native path carries embedOptions
    // (dimensions/revision) and needs no tokenizer. See task-A-report.md.
    const llm = await withQmdEnv({}, () => createConfiguredLLM({
      embed: `${baseUrl()}#uri-model`,
    }));
    expect(llm).toBeInstanceOf(LlamaCpp);
  });

  it("returns the local backend when nothing remote is configured", async () => {
    const llm = await withQmdEnv({}, () => createConfiguredLLM(undefined, {
      embedModel: "hf:local/embed.gguf",
    }));
    expect(llm).toBeInstanceOf(LlamaCpp);
  });

  it("throws on incomplete remote config (url without model)", () => {
    expect(() => withRemoteEnvCleared(() => createConfiguredLLM({ embed_api_url: baseUrl() })))
      .toThrow(/incomplete remote embedding/i);
  });

  it("throws on incomplete remote config (model without url)", () => {
    expect(() => withRemoteEnvCleared(() => createConfiguredLLM({ embed_api_model: "bge-m3" })))
      .toThrow(/incomplete remote embedding/i);
  });
});

// =============================================================================
// Task B: config/trust alignment
//   B.1 The fork's remote path is operator config (env/QMD_*API*), read inside
//   createConfiguredLLM regardless of the project-local trust gate. These tests
//   pin the gating behavior with no project-local config in scope.
// =============================================================================

describe("createConfiguredLLM — trust alignment (B.1)", () => {
  // Hermetic config isolation (same idiom as the format tests above): the
  // assertions must not depend on the host's ~/.config/qmd/index.yml.
  let savedConfigDir: string | undefined;
  let savedPromptFormat: string | undefined;
  beforeEach(() => {
    savedConfigDir = process.env.QMD_CONFIG_DIR;
    savedPromptFormat = process.env.QMD_EMBED_PROMPT_FORMAT;
    process.env.QMD_CONFIG_DIR = "/nonexistent-qmd-upgrade-test";
    delete process.env.QMD_EMBED_PROMPT_FORMAT;
    resetEmbedPromptFormatCacheForTest();
  });
  afterEach(() => {
    if (savedConfigDir === undefined) delete process.env.QMD_CONFIG_DIR;
    else process.env.QMD_CONFIG_DIR = savedConfigDir;
    if (savedPromptFormat === undefined) delete process.env.QMD_EMBED_PROMPT_FORMAT;
    else process.env.QMD_EMBED_PROMPT_FORMAT = savedPromptFormat;
    resetEmbedPromptFormatCacheForTest();
  });

  it("activates the remote backend from env vars with no project-local config", async () => {
    const llm = await withQmdEnv(
      { QMD_EMBED_API_URL: baseUrl(), QMD_EMBED_API_MODEL: "env-embed" },
      () => createConfiguredLLM(),
    );
    expect(llm).toBeInstanceOf(HybridLLM);
    expect(llm.usesRemoteEmbedding).toBe(true);
    expect(llm.embedModelName).toBe("env-embed");
  });

  it("returns the plain local backend when neither env var is set", async () => {
    const llm = await withQmdEnv({}, () => createConfiguredLLM(undefined, {
      embedModel: "hf:local/embed.gguf",
    }));
    expect(llm).toBeInstanceOf(LlamaCpp);
    expect(llm).not.toBeInstanceOf(HybridLLM);
    expect(llm.usesRemoteEmbedding).not.toBe(true);
  });
});

// =============================================================================
// FIX 3: the CLI trust gate passes forkRemoteConfigKeys(config.models) when a
// project-local config is untrusted, so the fork's YAML *_api_* keys still
// reach createConfiguredLLM. These tests pin the extraction contract.
// =============================================================================

describe("forkRemoteConfigKeys — trust-gate extraction (FIX 3)", () => {
  it("extracts every fork *_api_* key plus embed_prompt_format, and nothing else", () => {
    const picked = forkRemoteConfigKeys({
      embed: "http://embed.invalid/v1#some-model",
      embedOptions: { dimensions: 2 },
      rerank: "jev:local-reranker",
      rerankOptions: { model: "rerank-uri" },
      generate: "hf:local/gen.gguf",
      embed_api_url: "http://embed-api.invalid/v1",
      embed_api_model: "bge-m3",
      embed_api_key: "embed-key",
      rerank_api_url: "http://rerank.invalid/v1",
      rerank_api_model: "reranker",
      rerank_api_key: "rerank-key",
      expand_api_url: "http://expand.invalid/v1",
      expand_api_model: "expander",
      expand_api_key: "expand-key",
      embed_prompt_format: "embeddinggemma",
    });
    expect(picked).toEqual({
      embed_api_url: "http://embed-api.invalid/v1",
      embed_api_model: "bge-m3",
      embed_api_key: "embed-key",
      rerank_api_url: "http://rerank.invalid/v1",
      rerank_api_model: "reranker",
      rerank_api_key: "rerank-key",
      expand_api_url: "http://expand.invalid/v1",
      expand_api_model: "expander",
      expand_api_key: "expand-key",
      embed_prompt_format: "embeddinggemma",
    });
    // Gated upstream keys (custom model URIs/options) must NOT ride along.
    expect(picked).not.toHaveProperty("embed");
    expect(picked).not.toHaveProperty("embedOptions");
    expect(picked).not.toHaveProperty("rerank");
    expect(picked).not.toHaveProperty("rerankOptions");
    expect(picked).not.toHaveProperty("generate");
  });

  it("returns undefined when no fork keys are present", () => {
    expect(forkRemoteConfigKeys(undefined)).toBeUndefined();
    expect(forkRemoteConfigKeys({
      embed: "hf:local/embed.gguf",
      embedOptions: { dimensions: 2 },
    })).toBeUndefined();
  });

  it("the picked keys alone activate the fork remote path (YAML-only, env cleared)", async () => {
    // Mirrors the untrusted-project-local-config scenario: the CLI hands
    // createConfiguredLLM only the extracted fork keys.
    const llm = await withQmdEnv({}, () => createConfiguredLLM(forkRemoteConfigKeys({
      embed_api_url: "http://yaml-embed.invalid/v1",
      embed_api_model: "yaml-embed",
    }), { embedModel: "hf:local/embed.gguf" }));
    expect(llm).toBeInstanceOf(HybridLLM);
    expect(llm.usesRemoteEmbedding).toBe(true);
    expect(llm.embedModelName).toBe("yaml-embed");
  });
});

describe("RemoteLLM.embedBatch delegates to RemoteEmbedder (A.2)", () => {
  it("splits >64 texts into requests of at most 64 (effective batch = min(maxBatchSize, 64))", async () => {
    const chunkSizes: number[] = [];
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch").mockImplementation(
      async (texts: string[]) => {
        chunkSizes.push(texts.length);
        return texts.map((_, i) => [i, 0.5]);
      },
    );
    try {
      const llm = createRemoteLLM({ maxBatchSize: 100 });
      const texts = Array.from({ length: 100 }, (_, i) => `text ${i}`);
      const results = await llm.embedBatch(texts);
      expect(results).toHaveLength(100);
      // maxBatchSize 100 is capped by RemoteEmbedder's 64-input hard limit.
      expect(chunkSizes).toEqual([64, 36]);
      // Chunk-local indices prove order across the chunk boundary: the stub
      // numbers vectors 0..len-1 within each request.
      expect(results[63]!.embedding).toEqual([63, 0.5]);
      expect(results[64]!.embedding).toEqual([0, 0.5]);
      expect(results[99]!.embedding).toEqual([35, 0.5]);
    } finally {
      spy.mockRestore();
    }
  });

  it("respects maxBatchSize below the 64-input ceiling", async () => {
    const chunkSizes: number[] = [];
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch").mockImplementation(
      async (texts: string[]) => {
        chunkSizes.push(texts.length);
        return texts.map((_, i) => [i]);
      },
    );
    try {
      const llm = createRemoteLLM(); // default maxBatchSize: 32
      const texts = Array.from({ length: 40 }, (_, i) => `t${i}`);
      await llm.embedBatch(texts);
      expect(chunkSizes).toEqual([32, 8]);
    } finally {
      spy.mockRestore();
    }
  });

  it("propagates an oversized-input error through the circuit breaker", async () => {
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch").mockRejectedValue(
      new Error("Invalid remote embedding inputs (max 64 inputs, 64 KiB each)"),
    );
    try {
      const llm = createRemoteLLM();
      // Trip the breaker (maxFailures = 3) with oversized-input rejections.
      for (let i = 0; i < 3; i++) {
        await expect(llm.embed("x".repeat(70 * 1024)))
          .rejects.toThrow("Invalid remote embedding inputs");
      }
      // Breaker open: fail fast without touching the embedder again.
      const callsBefore = spy.mock.calls.length;
      await expect(llm.embed("small")).rejects.toThrow("circuit breaker");
      expect(spy.mock.calls.length).toBe(callsBefore);
    } finally {
      spy.mockRestore();
    }
  });

  it("tags results with the configured model name, not the RemoteEmbedder hash", async () => {
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch").mockResolvedValue([[0.1, 0.2, 0.3]]);
    try {
      const llm = createRemoteLLM({ embedApiModel: "embed" });
      expect(llm.embedModelName).toBe("embed");
      const results = await llm.embedBatch(["hello"]);
      expect(results[0]!.embedding).toEqual([0.1, 0.2, 0.3]);
      // Ruling: vectors stay tagged with the plain configured model name so
      // production embeddings never need a forced re-embed.
      expect(results[0]!.model).toBe("embed");
      expect(results[0]!.model).not.toMatch(/^remote-openai:/);
    } finally {
      spy.mockRestore();
    }
  });

  it("throws on a dimension mismatch across calls", async () => {
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch")
      .mockResolvedValueOnce([[1, 2, 3]])
      .mockResolvedValueOnce([[1, 2]]);
    try {
      const llm = createRemoteLLM();
      // First call locks the expected dimension to 3.
      await llm.embedBatch(["first"]);
      // Second call returns 2-dim vectors: the remote model changed underneath.
      await expect(llm.embedBatch(["second"])).rejects.toThrow("dimension mismatch");
    } finally {
      spy.mockRestore();
    }
  });

  it("does not penalize the circuit breaker for caller-initiated aborts", async () => {
    setMockHandler((_req, body) => {
      const parsed = JSON.parse(body);
      return {
        status: 200,
        body: {
          data: parsed.input.map((_: string, i: number) => ({ embedding: [0.5], index: i })),
        },
      };
    });
    const llm = createRemoteLLM();
    const controller = new AbortController();
    controller.abort();
    // Already-aborted signal: the embedder rejects before any HTTP request.
    await expect(llm.embedBatch(["x"], { signal: controller.signal })).rejects.toThrow();
    // The breaker stayed closed: a subsequent uncancelled call succeeds.
    const results = await llm.embedBatch(["y"]);
    expect(results[0]!.embedding).toEqual([0.5]);
  });
});

describe("pre-flight probe (A.3)", () => {
  it("fails fast through HybridLLM when the embed endpoint is unreachable", async () => {
    const port = await reserveClosedPort();
    const remote = createRemoteLLM({ embedApiUrl: `http://127.0.0.1:${port}/v1` });
    const hybrid = new HybridLLM(remote, createMockLocalLLM());
    // Mirrors the CLI vectorIndex probe: llm.embed("preflight probe", { model }).
    // The CLI wrapper adds the configured model name around this error.
    await expect(hybrid.embed("preflight probe", { model: "test-model" }))
      .rejects.toThrow("Remote model request failed");
  });

  it("repeated probe failures trip the embed circuit breaker", async () => {
    const port = await reserveClosedPort();
    const llm = createRemoteLLM({ embedApiUrl: `http://127.0.0.1:${port}/v1` });
    for (let i = 0; i < 3; i++) {
      await expect(llm.embed("preflight probe")).rejects.toThrow("Remote model request failed");
    }
    await expect(llm.embed("preflight probe")).rejects.toThrow("circuit breaker");
  });
});

// =============================================================================
// Production fix: embed read timeout must survive the RemoteEmbedder migration
// (QMD_REMOTE_READ_TIMEOUT / embedReadTimeoutMs was dead on the embed path
// once postModelJson's hardcoded 30s cap took over; a caller signal can only
// shorten a deadline, never extend it).
// =============================================================================

describe("embed read timeout plumbing", () => {
  it("postModelJson aborts at a custom timeoutMs when the response is delayed", async () => {
    // Simulate a slow embed server: fetch resolves long after the timeout fired.
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      await new Promise((resolve) => setTimeout(resolve, 150));
      return Response.json({ model: "m", data: [] });
    });
    try {
      await expect(
        postModelJson(
          "http://127.0.0.1:1/v1/embeddings",
          { model: "m", input: ["x"] },
          undefined,
          undefined,
          40, // custom timeout: aborts at 40ms, well before the 150ms response
        ),
      ).rejects.toThrow("Remote model request aborted");
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it("RemoteLLM.embedBatch forwards embedReadTimeoutMs to the embedder", async () => {
    const spy = vi.spyOn(RemoteEmbedder.prototype, "embedBatch").mockResolvedValue([[0.1, 0.2]]);
    try {
      const llm = createRemoteLLM({ embedReadTimeoutMs: 12345 });
      await llm.embedBatch(["hello"]);
      // Third argument is the configured read timeout; without it postModelJson
      // would cap embeds at its 30s default and ignore QMD_REMOTE_READ_TIMEOUT.
      expect(spy).toHaveBeenCalledWith(["hello"], undefined, 12345);
    } finally {
      spy.mockRestore();
    }
  });
});
