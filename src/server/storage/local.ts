import { createHash } from "node:crypto";
import {
  mkdir,
  readdir,
  readFile,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import path from "node:path";

import { readEnvValue } from "./config";

interface LocalKvRecord {
  key: string;
  value: string;
  expiresAt: string | null;
}

interface LocalQuotaRecord {
  key: string;
  usedTokens: number;
  expiresAt: string | null;
}

function getLocalStorageRoot(): string {
  return path.resolve(
    process.cwd(),
    readEnvValue("LOCAL_STORAGE_DIR") ?? ".local-data/gitdiagram",
  );
}

function assertSafeSegment(segment: string, original: string): string {
  if (!segment || segment === "." || segment === "..") {
    throw new Error(`Invalid local storage segment in ${original}.`);
  }

  return segment;
}

function splitObjectKey(key: string): string[] {
  const segments = key
    .split("/")
    .filter(Boolean)
    .map((segment) => assertSafeSegment(segment, key));

  if (segments.length === 0) {
    throw new Error("Local storage key cannot be empty.");
  }

  return segments;
}

function getObjectPath(bucket: string, key: string): string {
  return path.join(
    getLocalStorageRoot(),
    "objects",
    assertSafeSegment(bucket, bucket),
    ...splitObjectKey(key),
  );
}

function getKvPath(key: string): string {
  return path.join(
    getLocalStorageRoot(),
    "kv",
    `${createHash("sha256").update(key).digest("hex")}.json`,
  );
}

function getQuotaPath(key: string): string {
  return path.join(
    getLocalStorageRoot(),
    "quota",
    `${createHash("sha256").update(key).digest("hex")}.json`,
  );
}

async function ensureParentDirectory(filePath: string): Promise<void> {
  await mkdir(path.dirname(filePath), { recursive: true });
}

function isNotFoundError(error: unknown): boolean {
  return (
    error instanceof Error &&
    "code" in error &&
    (error as { code?: string }).code === "ENOENT"
  );
}

function isExpired(expiresAt: string | null, now = Date.now()): boolean {
  if (!expiresAt) {
    return false;
  }

  const expiresAtMillis = Date.parse(expiresAt);
  return Number.isFinite(expiresAtMillis) && expiresAtMillis <= now;
}

async function removeFileIfPresent(filePath: string): Promise<void> {
  try {
    await rm(filePath, { force: true });
  } catch (error) {
    if (!isNotFoundError(error)) {
      throw error;
    }
  }
}

async function readJsonFile<T>(filePath: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(filePath, "utf8")) as T;
  } catch (error) {
    if (isNotFoundError(error)) {
      return null;
    }
    throw error;
  }
}

async function walkFiles(
  currentPath: string,
  relativePrefix = "",
): Promise<Array<{ key: string; filePath: string }>> {
  let directoryEntries;
  try {
    directoryEntries = await readdir(currentPath, { withFileTypes: true });
  } catch (error) {
    if (isNotFoundError(error)) {
      return [];
    }
    throw error;
  }

  const files: Array<{ key: string; filePath: string }> = [];

  for (const entry of directoryEntries) {
    const nextRelativePath = relativePrefix
      ? path.posix.join(relativePrefix, entry.name)
      : entry.name;
    const nextFilePath = path.join(currentPath, entry.name);

    if (entry.isDirectory()) {
      files.push(...(await walkFiles(nextFilePath, nextRelativePath)));
      continue;
    }

    files.push({
      key: nextRelativePath,
      filePath: nextFilePath,
    });
  }

  return files;
}

export async function getLocalJsonObject<T>(
  bucket: string,
  key: string,
): Promise<T | null> {
  return readJsonFile<T>(getObjectPath(bucket, key));
}

export async function putLocalJsonObject(
  bucket: string,
  key: string,
  payload: unknown,
): Promise<void> {
  const filePath = getObjectPath(bucket, key);
  await ensureParentDirectory(filePath);
  await writeFile(filePath, JSON.stringify(payload), "utf8");
}

export async function deleteLocalObject(
  bucket: string,
  key: string,
): Promise<void> {
  await removeFileIfPresent(getObjectPath(bucket, key));
}

export async function localObjectExists(
  bucket: string,
  key: string,
): Promise<boolean> {
  try {
    await stat(getObjectPath(bucket, key));
    return true;
  } catch (error) {
    if (isNotFoundError(error)) {
      return false;
    }
    throw error;
  }
}

export async function listLocalObjects(
  bucket: string,
  prefix: string,
): Promise<Array<{ key: string; lastModified: string | null; size: number | null }>> {
  const rootPath = path.join(
    getLocalStorageRoot(),
    "objects",
    assertSafeSegment(bucket, bucket),
  );
  const files = await walkFiles(rootPath);

  const prefixedFiles = prefix
    ? files.filter((entry) => entry.key.startsWith(prefix))
    : files;

  return Promise.all(
    prefixedFiles.map(async (entry) => {
      const fileStat = await stat(entry.filePath);
      return {
        key: entry.key,
        lastModified: fileStat.mtime.toISOString(),
        size: fileStat.size,
      };
    }),
  );
}

export async function getLocalKv(key: string): Promise<string | null> {
  const filePath = getKvPath(key);
  const record = await readJsonFile<LocalKvRecord>(filePath);
  if (!record) {
    return null;
  }

  if (isExpired(record.expiresAt)) {
    await removeFileIfPresent(filePath);
    return null;
  }

  return record.value;
}

export async function setLocalKv(
  key: string,
  value: string,
  ttlSeconds?: number,
): Promise<void> {
  const filePath = getKvPath(key);
  await ensureParentDirectory(filePath);
  await writeFile(
    filePath,
    JSON.stringify({
      key,
      value,
      expiresAt:
        typeof ttlSeconds === "number" && ttlSeconds > 0
          ? new Date(Date.now() + ttlSeconds * 1000).toISOString()
          : null,
    } satisfies LocalKvRecord),
    "utf8",
  );
}

export async function deleteLocalKv(key: string): Promise<void> {
  await removeFileIfPresent(getKvPath(key));
}

async function readQuotaRecord(key: string): Promise<LocalQuotaRecord | null> {
  const filePath = getQuotaPath(key);
  const record = await readJsonFile<LocalQuotaRecord>(filePath);
  if (!record) {
    return null;
  }

  if (isExpired(record.expiresAt)) {
    await removeFileIfPresent(filePath);
    return null;
  }

  return record;
}

export async function getLocalQuotaUsedTokens(key: string): Promise<number> {
  const record = await readQuotaRecord(key);
  return record?.usedTokens ?? 0;
}

export async function commitLocalQuotaUsedTokens(params: {
  key: string;
  committedTokens: number;
  ttlSeconds: number;
}): Promise<number> {
  const filePath = getQuotaPath(params.key);
  const currentUsedTokens = await getLocalQuotaUsedTokens(params.key);
  const nextUsedTokens =
    currentUsedTokens + Math.max(Math.trunc(params.committedTokens), 0);

  await ensureParentDirectory(filePath);
  await writeFile(
    filePath,
    JSON.stringify({
      key: params.key,
      usedTokens: nextUsedTokens,
      expiresAt: new Date(
        Date.now() + Math.max(Math.trunc(params.ttlSeconds), 0) * 1000,
      ).toISOString(),
    } satisfies LocalQuotaRecord),
    "utf8",
  );

  return nextUsedTokens;
}
