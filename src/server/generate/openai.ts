import OpenAI from "openai";
import { zodTextFormat } from "openai/helpers/zod";
import { z, type ZodType } from "zod";

import type { GenerationTokenUsage } from "~/features/diagram/cost";
import {
  getProviderLabel,
  type AIProvider,
} from "~/server/generate/model-config";
import { normalizeGenerationUsage } from "~/server/generate/pricing";

export type ReasoningEffort = "low" | "medium" | "high";

function getEnvApiKey(provider: AIProvider): string | undefined {
  if (provider === "openrouter") {
    return process.env.OPENROUTER_API_KEY?.trim();
  }

  if (provider === "lmstudio") {
    return process.env.LMSTUDIO_API_KEY?.trim();
  }

  return process.env.OPENAI_API_KEY?.trim();
}

function getOpenRouterHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  const siteUrl = process.env.OPENROUTER_SITE_URL?.trim();
  const appName = process.env.OPENROUTER_APP_NAME?.trim() || "GitDiagram";

  if (siteUrl) {
    headers["HTTP-Referer"] = siteUrl;
  }

  if (appName) {
    headers["X-OpenRouter-Title"] = appName;
  }

  return headers;
}

function createClient(provider: AIProvider, apiKey: string): OpenAI {
  if (provider === "openrouter") {
    return new OpenAI({
      apiKey,
      baseURL: "https://openrouter.ai/api/v1",
      defaultHeaders: getOpenRouterHeaders(),
      maxRetries: 0,
    });
  }

  if (provider === "lmstudio") {
    return new OpenAI({
      apiKey,
      baseURL:
        process.env.LMSTUDIO_BASE_URL?.trim() || "http://127.0.0.1:1234/v1",
      maxRetries: 0,
    });
  }

  return new OpenAI({
    apiKey,
    maxRetries: 0,
  });
}

function resolveApiKey(provider: AIProvider, overrideApiKey?: string): string {
  const apiKey = overrideApiKey?.trim() || getEnvApiKey(provider);
  if (provider === "lmstudio") {
    return apiKey || "lm-studio";
  }
  if (!apiKey) {
    throw new Error(
      `Missing ${getProviderLabel(provider)} API key. Set ${
        provider === "openrouter" ? "OPENROUTER_API_KEY" : "OPENAI_API_KEY"
      } or provide api_key in request.`,
    );
  }
  return apiKey;
}

export function estimateTokens(text: string): number {
  // Conservative local estimate used when we deliberately avoid billable count calls.
  return text.length === 0 ? 0 : Math.ceil(text.length / 3) + 32;
}

interface StreamCompletionParams {
  provider: AIProvider;
  model: string;
  systemPrompt: string;
  userPrompt: string;
  apiKey?: string;
  reasoningEffort?: ReasoningEffort;
  maxOutputTokens?: number;
  signal?: AbortSignal;
}

interface StructuredCompletionParams<T> {
  provider: AIProvider;
  model: string;
  systemPrompt: string;
  userPrompt: string;
  schema: ZodType<T>;
  schemaName: string;
  apiKey?: string;
  reasoningEffort?: ReasoningEffort;
  maxOutputTokens?: number;
  signal?: AbortSignal;
}

interface StreamCompletionResult {
  stream: AsyncGenerator<string, void, void>;
  usagePromise: Promise<GenerationTokenUsage | null>;
}

export class StructuredOutputError extends Error {
  rawText?: string;

  constructor(message: string, options?: { rawText?: string }) {
    super(message);
    this.name = "StructuredOutputError";
    this.rawText = options?.rawText;
  }
}

function usesChatCompletionsFallback(provider: AIProvider): boolean {
  return provider === "lmstudio";
}

function stripMarkdownCodeFence(text: string): string {
  const trimmed = text.trim();
  const fencedMatch = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/iu);
  if (fencedMatch?.[1]) {
    return fencedMatch[1].trim();
  }
  return trimmed;
}

function extractJsonCandidate(text: string): string {
  const unfenced = stripMarkdownCodeFence(text);
  const firstBrace = unfenced.indexOf("{");
  const lastBrace = unfenced.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace !== -1 && lastBrace > firstBrace) {
    return unfenced.slice(firstBrace, lastBrace + 1).trim();
  }
  return unfenced;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function pickArray(
  source: Record<string, unknown>,
  keys: string[],
): Record<string, unknown>[] {
  for (const key of keys) {
    const value = source[key];
    if (Array.isArray(value)) {
      return value.filter(isRecord);
    }
  }

  return [];
}

function pickString(
  source: Record<string, unknown>,
  keys: string[],
): string | undefined {
  for (const key of keys) {
    const value = source[key];
    if (typeof value === "string" && value.trim()) {
      return value.trim();
    }
    if (typeof value === "number" || typeof value === "boolean") {
      return String(value);
    }
  }

  return undefined;
}

function pickNullableString(
  source: Record<string, unknown>,
  keys: string[],
): string | null {
  const value = pickString(source, keys);
  return value ?? null;
}

function normalizeGraphIdentifier(
  value: string | undefined,
  prefix: string,
  index: number,
): string {
  const normalized = (value ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .replace(/_+/g, "_");
  const withFallback = normalized || `${prefix}_${index + 1}`;
  return /^[a-z]/.test(withFallback)
    ? withFallback
    : `${prefix}_${withFallback}`;
}

function normalizeNodeShape(value: string | undefined): string | null {
  const normalized = value?.trim().toLowerCase();
  switch (normalized) {
    case "box":
    case "database":
    case "queue":
    case "document":
    case "circle":
    case "hexagon":
      return normalized;
    case "db":
    case "storage":
      return "database";
    case "doc":
    case "file":
      return "document";
    default:
      return null;
  }
}

function normalizeEdgeStyle(value: string | undefined): string | null {
  const normalized = value?.trim().toLowerCase();
  switch (normalized) {
    case undefined:
      return null;
    case "solid":
    case "default":
    case "direct":
    case "normal":
      return "solid";
    case "dashed":
    case "dotted":
    case "indirect":
    case "optional":
    case "async":
      return "dashed";
    default:
      return null;
  }
}

function buildLmStudioSchemaInstruction<T>(
  schema: ZodType<T>,
  schemaName: string,
): string {
  const jsonSchema = z.toJSONSchema(schema);
  return [
    `Return exactly one JSON object for schema "${schemaName}".`,
    "The response must contain JSON only.",
    "Do not wrap the JSON in markdown fences.",
    "Do not add commentary before or after the JSON.",
    "Every required property must be present.",
    "When a nullable field does not apply, set it to null instead of omitting it.",
    "JSON Schema:",
    JSON.stringify(jsonSchema, null, 2),
  ].join("\n");
}

function normalizeDiagramGraphPayload(parsed: unknown): unknown {
  if (!isRecord(parsed)) {
    return parsed;
  }

  const root =
    (isRecord(parsed.graph) && parsed.graph) ||
    (isRecord(parsed.diagram) && parsed.diagram) ||
    parsed;

  const rawGroups = pickArray(root, [
    "groups",
    "groupings",
    "clusters",
    "domains",
    "subsystems",
  ]);
  const rawNodes = pickArray(root, [
    "nodes",
    "components",
    "modules",
    "services",
    "entities",
    "items",
  ]);
  const rawEdges = pickArray(root, [
    "edges",
    "relationships",
    "connections",
    "links",
    "flows",
  ]);

  const groupIdMap = new Map<string, string>();
  const groups = rawGroups.map((group, index) => {
    const label =
      pickString(group, ["label", "name", "title"]) ?? `Group ${index + 1}`;
    const id = normalizeGraphIdentifier(
      pickString(group, ["id", "key", "groupId", "group_id", "name", "label"]),
      "group",
      index,
    );
    groupIdMap.set(label.toLowerCase(), id);
    groupIdMap.set(id, id);
    return {
      id,
      label,
      description: pickNullableString(group, [
        "description",
        "details",
        "summary",
        "purpose",
      ]),
    };
  });

  const inferredGroups = new Map<string, { id: string; label: string }>();
  rawNodes.forEach((node, index) => {
    const groupLabel = pickString(node, [
      "group",
      "groupLabel",
      "group_label",
      "groupName",
      "group_name",
    ]);
    const groupIdCandidate = pickString(node, [
      "groupId",
      "group_id",
      "clusterId",
      "cluster_id",
      "domainId",
      "domain_id",
    ]);

    const rawGroup = groupLabel ?? groupIdCandidate;
    if (!rawGroup) {
      return;
    }

    const normalizedId = normalizeGraphIdentifier(
      groupIdCandidate ?? groupLabel,
      "group",
      index,
    );

    if (!groupIdMap.has(rawGroup.toLowerCase()) && !inferredGroups.has(normalizedId)) {
      inferredGroups.set(normalizedId, {
        id: normalizedId,
        label: groupLabel ?? rawGroup,
      });
    }
  });

  for (const inferredGroup of inferredGroups.values()) {
    groups.push({
      id: inferredGroup.id,
      label: inferredGroup.label,
      description: null,
    });
    groupIdMap.set(inferredGroup.id, inferredGroup.id);
    groupIdMap.set(inferredGroup.label.toLowerCase(), inferredGroup.id);
  }

  const nodeReferenceMap = new Map<string, string>();
  const nodes = rawNodes.map((node, index) => {
    const label =
      pickString(node, ["label", "name", "title", "id"]) ?? `Node ${index + 1}`;
    const originalId = pickString(node, [
      "id",
      "nodeId",
      "node_id",
      "key",
      "name",
      "label",
      "title",
    ]);
    const id = normalizeGraphIdentifier(originalId ?? label, "node", index);
    const groupReference = pickString(node, [
      "groupId",
      "group_id",
      "group",
      "groupLabel",
      "group_label",
      "groupName",
      "group_name",
      "clusterId",
      "cluster_id",
      "domainId",
      "domain_id",
    ]);
    const normalizedGroupId = groupReference
      ? groupIdMap.get(groupReference.toLowerCase()) ??
        groupIdMap.get(groupReference) ??
        normalizeGraphIdentifier(groupReference, "group", index)
      : null;

    for (const alias of new Set([originalId, label, pickString(node, ["title", "name"])])) {
      if (alias) {
        nodeReferenceMap.set(alias.trim().toLowerCase(), id);
      }
    }
    nodeReferenceMap.set(id, id);

    return {
      id,
      label,
      type:
        pickString(node, ["type", "kind", "category", "role"]) ?? "component",
      description: pickNullableString(node, [
        "description",
        "details",
        "summary",
        "purpose",
      ]),
      groupId: normalizedGroupId,
      path: pickNullableString(node, [
        "path",
        "file",
        "filePath",
        "file_path",
        "repoPath",
        "repo_path",
      ]),
      shape: normalizeNodeShape(
        pickString(node, ["shape", "nodeShape", "node_shape", "icon"]),
      ),
    };
  });

  const edges = rawEdges.map((edge, index) => {
    const fromReference = pickString(edge, [
      "from",
      "source",
      "sourceId",
      "source_id",
      "start",
      "origin",
    ]);
    const toReference = pickString(edge, [
      "to",
      "target",
      "targetId",
      "target_id",
      "end",
      "destination",
    ]);
    const from =
      (fromReference &&
        nodeReferenceMap.get(fromReference.trim().toLowerCase())) ??
      normalizeGraphIdentifier(fromReference, "node", index);
    const to =
      (toReference && nodeReferenceMap.get(toReference.trim().toLowerCase())) ??
      normalizeGraphIdentifier(toReference, "node", index + 1);

    return {
      from,
      to,
      label: pickNullableString(edge, [
        "label",
        "name",
        "type",
        "relation",
        "relationship",
      ]),
      description: pickNullableString(edge, [
        "description",
        "details",
        "summary",
        "purpose",
      ]),
      style: normalizeEdgeStyle(
        pickString(edge, ["style", "lineStyle", "line_style", "kind"]),
      ),
    };
  });

  return {
    groups,
    nodes,
    edges,
  };
}

function normalizeStructuredPayload<T>(
  parsed: unknown,
  schemaName: string,
  _schema: ZodType<T>,
): unknown {
  if (schemaName === "diagram_graph") {
    return normalizeDiagramGraphPayload(parsed);
  }

  return parsed;
}

function buildRawOutputPreview(rawText: string): string {
  const normalized = rawText.trim().replace(/\s+/g, " ");
  return normalized.length <= 320
    ? normalized
    : `${normalized.slice(0, 317)}...`;
}

function getResponseFailureMessage(response: {
  error?: { message?: string | null } | null;
  incomplete_details?: { reason?: string | null } | null;
}): string {
  if (response.error?.message) {
    return response.error.message;
  }

  if (response.incomplete_details?.reason) {
    return `OpenAI response incomplete: ${response.incomplete_details.reason}.`;
  }

  return "OpenAI response did not complete successfully.";
}

function isRecoverableMaxOutputIncomplete(params: {
  response: {
    incomplete_details?: { reason?: string | null } | null;
  };
  hasVisibleOutput: boolean;
}): boolean {
  return (
    params.hasVisibleOutput &&
    params.response.incomplete_details?.reason === "max_output_tokens"
  );
}

async function retrieveUsageFromResponseId(
  client: OpenAI,
  responseId: string | undefined,
  signal?: AbortSignal,
): Promise<GenerationTokenUsage | null> {
  if (!responseId) {
    return null;
  }

  const response = await client.responses.retrieve(
    responseId,
    undefined,
    signal ? { signal } : undefined,
  );
  return normalizeGenerationUsage(response.usage);
}

export async function streamCompletion({
  provider,
  model,
  systemPrompt,
  userPrompt,
  apiKey,
  reasoningEffort,
  maxOutputTokens,
  signal,
}: StreamCompletionParams): Promise<StreamCompletionResult> {
  const client = createClient(provider, resolveApiKey(provider, apiKey));

  if (usesChatCompletionsFallback(provider)) {
    const stream = await client.chat.completions.create(
      {
        model,
        stream: true,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userPrompt },
        ],
        ...(maxOutputTokens ? { max_tokens: maxOutputTokens } : {}),
        stream_options: {
          include_usage: true,
        },
      },
      signal ? { signal } : undefined,
    );

    let usageSettled = false;
    let resolveUsage!: (usage: GenerationTokenUsage | null) => void;
    let rejectUsage!: (error: unknown) => void;
    const usagePromise = new Promise<GenerationTokenUsage | null>(
      (resolve, reject) => {
        resolveUsage = resolve;
        rejectUsage = reject;
      },
    );

    async function* outputStream(): AsyncGenerator<string, void, void> {
      let finalUsage: GenerationTokenUsage | null = null;

      try {
        for await (const chunk of stream) {
          if (chunk.usage) {
            finalUsage = normalizeGenerationUsage(chunk.usage);
          }

          const delta = chunk.choices[0]?.delta?.content;
          if (typeof delta === "string" && delta.length > 0) {
            yield delta;
          }
        }

        usageSettled = true;
        resolveUsage(finalUsage);
      } catch (error) {
        usageSettled = true;
        rejectUsage(error);
        throw error;
      } finally {
        if (!usageSettled) {
          resolveUsage(null);
        }
      }
    }

    return {
      stream: outputStream(),
      usagePromise,
    };
  }

  const stream = await client.responses.create(
    {
      model,
      stream: true,
      input: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
      ...(reasoningEffort ? { reasoning: { effort: reasoningEffort } } : {}),
      ...(maxOutputTokens ? { max_output_tokens: maxOutputTokens } : {}),
    },
    signal ? { signal } : undefined,
  );

  let usageSettled = false;
  let resolveUsage!: (usage: GenerationTokenUsage | null) => void;
  let rejectUsage!: (error: unknown) => void;
  const usagePromise = new Promise<GenerationTokenUsage | null>(
    (resolve, reject) => {
      resolveUsage = resolve;
      rejectUsage = reject;
    },
  );

  async function* outputStream(): AsyncGenerator<string, void, void> {
    let responseId: string | undefined;
    let finalUsage: GenerationTokenUsage | null = null;
    let hasVisibleOutput = false;

    try {
      for await (const event of stream) {
        const response = "response" in event ? event.response : undefined;
        if (response?.id) {
          responseId = response.id;
        }

        if (event.type === "response.output_text.delta") {
          if (event.delta) {
            hasVisibleOutput = true;
            yield event.delta;
          }
          continue;
        }

        if (event.type === "response.completed") {
          finalUsage = normalizeGenerationUsage(event.response.usage);
          continue;
        }

        if (event.type === "response.failed") {
          throw new Error(getResponseFailureMessage(event.response));
        }

        if (event.type === "response.incomplete") {
          if (
            isRecoverableMaxOutputIncomplete({
              response: event.response,
              hasVisibleOutput,
            })
          ) {
            finalUsage =
              normalizeGenerationUsage(event.response.usage) ?? finalUsage;
            continue;
          }

          throw new Error(getResponseFailureMessage(event.response));
        }

        if (event.type === "error") {
          const message = event.message ?? "OpenAI stream failed.";
          throw new Error(message);
        }
      }

      if (!finalUsage) {
        try {
          finalUsage = await retrieveUsageFromResponseId(client, responseId, signal);
        } catch {
          finalUsage = null;
        }
      }

      usageSettled = true;
      resolveUsage(finalUsage);
    } catch (error) {
      usageSettled = true;
      rejectUsage(error);
      throw error;
    } finally {
      if (!usageSettled) {
        resolveUsage(null);
      }
    }
  }

  return {
    stream: outputStream(),
    usagePromise,
  };
}

interface CountInputTokensParams {
  provider: AIProvider;
  model: string;
  systemPrompt: string;
  userPrompt: string;
  apiKey?: string;
  reasoningEffort?: ReasoningEffort;
}

export async function countInputTokens({
  provider,
  model,
  systemPrompt,
  userPrompt,
  apiKey,
  reasoningEffort,
}: CountInputTokensParams): Promise<number> {
  const client = createClient(provider, resolveApiKey(provider, apiKey));

  const response = await client.responses.inputTokens.count({
    model,
    input: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    ...(reasoningEffort ? { reasoning: { effort: reasoningEffort } } : {}),
  });

  return response.input_tokens;
}

export async function generateStructuredOutput<T>({
  provider,
  model,
  systemPrompt,
  userPrompt,
  schema,
  schemaName,
  apiKey,
  reasoningEffort,
  maxOutputTokens,
  signal,
}: StructuredCompletionParams<T>): Promise<{
  output: T;
  rawText: string;
  usage: GenerationTokenUsage | null;
}> {
  const client = createClient(provider, resolveApiKey(provider, apiKey));

  if (usesChatCompletionsFallback(provider)) {
    const schemaInstruction = buildLmStudioSchemaInstruction(schema, schemaName);
    const response = await client.chat.completions.create(
      {
        model,
        messages: [
          {
            role: "system",
            content: `${systemPrompt}\n\n${schemaInstruction}`,
          },
          {
            role: "user",
            content: `${userPrompt}\n\nReturn only the JSON object that matches the schema.`,
          },
        ],
        temperature: 0,
        ...(maxOutputTokens ? { max_tokens: maxOutputTokens } : {}),
      },
      signal ? { signal } : undefined,
    );

    const rawText = response.choices[0]?.message?.content?.trim() || "";
    if (!rawText) {
      throw new Error("LM Studio structured output returned no text.");
    }

    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(extractJsonCandidate(rawText)) as unknown;
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "JSON parsing failed.";
      throw new StructuredOutputError(
        `LM Studio structured output was not valid JSON: ${message}. Raw output preview: ${buildRawOutputPreview(
          rawText,
        )}`,
        { rawText },
      );
    }

    const normalizedPayload = normalizeStructuredPayload(
      parsedJson,
      schemaName,
      schema,
    );
    const parseResult = schema.safeParse(normalizedPayload);
    if (!parseResult.success) {
      throw new StructuredOutputError(
        `LM Studio structured output did not match the expected schema: ${JSON.stringify(
          parseResult.error.issues,
          null,
          2,
        )}. Raw output preview: ${buildRawOutputPreview(rawText)}`,
        { rawText },
      );
    }

    return {
      output: parseResult.data,
      rawText,
      usage: normalizeGenerationUsage(response.usage),
    };
  }

  try {
    const response = await client.responses.parse(
      {
        model,
        input: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userPrompt },
        ],
        text: {
          format: zodTextFormat(schema, schemaName),
        },
        ...(reasoningEffort ? { reasoning: { effort: reasoningEffort } } : {}),
        ...(maxOutputTokens ? { max_output_tokens: maxOutputTokens } : {}),
      },
      signal ? { signal } : undefined,
    );

    if (!response.output_parsed) {
      throw new Error("Structured output parsing returned no parsed payload.");
    }

    const rawText =
      response.output_text?.trim() ||
      JSON.stringify(response.output_parsed, null, 2);

    return {
      output: response.output_parsed,
      rawText,
      usage: normalizeGenerationUsage(response.usage),
    };
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Structured output request failed.";
    if (provider === "openrouter") {
      throw new Error(
        `OpenRouter model does not support the required structured graph output: ${message}`,
      );
    }
    throw error;
  }
}
