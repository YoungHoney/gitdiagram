const REMOTE_STORAGE_ENV_NAMES = [
  "R2_ACCOUNT_ID",
  "R2_ACCESS_KEY_ID",
  "R2_SECRET_ACCESS_KEY",
  "R2_PUBLIC_BUCKET",
  "R2_PRIVATE_BUCKET",
  "UPSTASH_REDIS_REST_URL",
  "UPSTASH_REDIS_REST_TOKEN",
] as const;

function readEnv(name: string): string | undefined {
  const value = process.env[name]?.trim();
  return value ? value : undefined;
}

export function readEnvValue(name: string): string | undefined {
  return readEnv(name);
}

export function readRequiredEnv(name: string): string {
  const value = readEnv(name);
  if (!value) {
    throw new Error(`Missing ${name}.`);
  }
  return value;
}

export type StorageProvider = "remote" | "local";

export function getStorageProvider(): StorageProvider {
  const explicitProvider = readEnv("STORAGE_PROVIDER")?.toLowerCase();
  if (
    explicitProvider === "local" ||
    explicitProvider === "filesystem" ||
    explicitProvider === "fs"
  ) {
    return "local";
  }

  if (
    explicitProvider === "remote" ||
    explicitProvider === "cloud" ||
    explicitProvider === "r2"
  ) {
    return "remote";
  }

  const hasAnyRemoteStorageEnv = REMOTE_STORAGE_ENV_NAMES.some((name) =>
    Boolean(readEnv(name)),
  );

  if (process.env.NODE_ENV !== "production" && !hasAnyRemoteStorageEnv) {
    return "local";
  }

  return "remote";
}

export function isLocalStorageProvider(): boolean {
  return getStorageProvider() === "local";
}
