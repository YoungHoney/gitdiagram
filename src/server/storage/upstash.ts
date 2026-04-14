import {
  isLocalStorageProvider,
  readRequiredEnv,
} from "~/server/storage/config";
import { deleteLocalKv, getLocalKv, setLocalKv } from "~/server/storage/local";

function getBaseUrl() {
  return readRequiredEnv("UPSTASH_REDIS_REST_URL").replace(/\/$/, "");
}

function getHeaders(): HeadersInit {
  return {
    Authorization: `Bearer ${readRequiredEnv("UPSTASH_REDIS_REST_TOKEN")}`,
    "Content-Type": "application/json",
  };
}

async function execute<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${getBaseUrl()}${path}`, {
    method: "POST",
    headers: getHeaders(),
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    throw new Error(
      `Upstash request failed (${response.status}): ${await response.text()}`,
    );
  }

  const payload = (await response.json()) as { result?: T; error?: string };
  if (payload.error) {
    throw new Error(`Upstash command failed: ${payload.error}`);
  }

  return payload.result as T;
}

export async function upstashCommand<T>(command: unknown[]): Promise<T> {
  if (isLocalStorageProvider()) {
    const [operation, key, value, expirationKeyword, ttlSeconds] = command;
    const normalizedOperation =
      typeof operation === "string" ? operation.toUpperCase() : "";

    if (normalizedOperation === "GET" && typeof key === "string") {
      return (await getLocalKv(key)) as T;
    }

    if (normalizedOperation === "DEL" && typeof key === "string") {
      await deleteLocalKv(key);
      return 1 as T;
    }

    if (
      normalizedOperation === "SET" &&
      typeof key === "string" &&
      typeof value === "string"
    ) {
      const ttl =
        expirationKeyword === "EX" && typeof ttlSeconds === "number"
          ? ttlSeconds
          : undefined;
      await setLocalKv(key, value, ttl);
      return "OK" as T;
    }

    throw new Error(
      `Unsupported local Upstash command: ${JSON.stringify(command)}`,
    );
  }

  return execute<T>("", command);
}

export async function upstashEval<T>(params: {
  script: string;
  keys?: string[];
  args?: Array<string | number>;
}): Promise<T> {
  const keys = params.keys ?? [];
  const args = params.args ?? [];
  return execute<T>("", ["EVAL", params.script, keys.length, ...keys, ...args]);
}
