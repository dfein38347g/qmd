/**
 * Hermetic isolation for embed-prompt-format resolution (shared test helper).
 *
 * The fork's resolveEmbedPromptFormat() reads the config dir (QMD_CONFIG_DIR,
 * default ~/.config/qmd), so a host config that sets embed_prompt_format
 * leaks into tests asserting default formatting or remote-passthrough
 * behavior. Call this inside a describe() body: it registers beforeEach /
 * afterEach hooks that
 *
 *   1. point QMD_CONFIG_DIR at a nonexistent dir, clear
 *      QMD_EMBED_PROMPT_FORMAT, and reset the format cache; then
 *   2. restore both env vars afterwards (deleting them when they were unset)
 *      and reset the cache again, so the next suite starts clean.
 *
 * Behavior is identical to the five inline copies this replaces (including
 * undefined handling and the double cache reset). Lives in _helpers/ with the
 * other shared test support code; vitest only collects *.test.ts files, so
 * this module is never run as a test itself.
 */
import { afterEach, beforeEach } from "vitest";
import { resetEmbedPromptFormatCacheForTest } from "../../src/llm.js";

export function useHermeticEmbedConfig(): void {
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
}