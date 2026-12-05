export const BASE = "http://localhost:8000";
export const WS_URL = BASE.replace("http", "ws");

let token = typeof sessionStorage !== "undefined" ? sessionStorage.getItem("tok") || "" : "";

export const getToken = () => token;

export const getUser = (): { username: string; role: string } | null => {
  try {
    return JSON.parse(sessionStorage.getItem("usr") || "null");
  } catch {
    return null;
  }
};

// Remove only SentinelOT session keys; do not clear unrelated sessionStorage data.
export const clearSession = () => {
  token = "";
  sessionStorage.removeItem("tok");
  sessionStorage.removeItem("usr");
};

export async function login(username: string, password: string) {
  const response = await fetch(`${BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || "Sign-in failed");
  }

  token = data.token;
  sessionStorage.setItem("tok", data.token);
  sessionStorage.setItem("usr", JSON.stringify({ username: data.username, role: data.role }));
  return data;
}

type ApiOptions = {
  method?: string;
  body?: unknown;
  raw?: boolean;
  signal?: AbortSignal;
};

export async function api(path: string, opts: ApiOptions = {}): Promise<any> {
  const hasBody = opts.body !== undefined;
  const headers: Record<string, string> = {
    Authorization: `Bearer ${token}`,
  };
  if (hasBody) headers["Content-Type"] = "application/json";

  const response = await fetch(`${BASE}${path}`, {
    method: opts.method || "GET",
    body: hasBody ? JSON.stringify(opts.body) : undefined,
    headers,
    signal: opts.signal,
  });

  if (response.status === 401) {
    // An aborted/stale request must not unexpectedly clear a newer session.
    if (!opts.signal?.aborted) {
      clearSession();
      window.location.reload();
    }
    throw new Error("Session expired. Sign in again.");
  }

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    const detail = typeof errorBody.detail === "string"
      ? errorBody.detail
      : typeof errorBody.message === "string"
        ? errorBody.message
        : response.statusText || `Request failed (${response.status})`;
    throw new Error(detail);
  }

  return opts.raw ? response : response.json();
}
