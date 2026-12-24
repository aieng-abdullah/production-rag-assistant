import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, apiUpload, getToken, setToken } from "./client";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });

const assign = vi.fn();

beforeEach(() => {
  localStorage.clear();
  assign.mockReset();
  vi.stubGlobal("location", { pathname: "/chat", assign });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("api", () => {
  it("sends the stored token as a Bearer header", async () => {
    setToken("tok-123");
    const fetchMock = vi.fn().mockResolvedValue(json({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(api("/usage")).resolves.toEqual({ ok: true });

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect((init.headers as Record<string, string>).Authorization).toBe(
      "Bearer tok-123",
    );
  });

  it("sends no Authorization header without a token", async () => {
    const fetchMock = vi.fn().mockResolvedValue(json({}));
    vi.stubGlobal("fetch", fetchMock);

    await api("/health");

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.headers).not.toHaveProperty("Authorization");
  });

  it("clears the token and redirects to /login on 401", async () => {
    setToken("stale");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json({}, 401)));

    await expect(api("/usage")).rejects.toMatchObject({ status: 401 });

    expect(getToken()).toBeNull();
    expect(assign).toHaveBeenCalledWith("/login");
  });

  it("does not redirect again when already on /login", async () => {
    vi.stubGlobal("location", { pathname: "/login", assign });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(json({}, 401)));

    await expect(api("/auth/login")).rejects.toBeInstanceOf(ApiError);

    expect(assign).not.toHaveBeenCalled();
  });

  it("surfaces the server detail on 429", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(json({ detail: "Daily quota reached" }, 429)),
    );

    await expect(api("/chat")).rejects.toMatchObject({
      status: 429,
      message: "Daily quota reached",
    });
  });

  it("falls back to the status text when detail is not a string", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: [{ msg: "bad" }] }), {
          status: 422,
          statusText: "Unprocessable Entity",
        }),
      ),
    );

    await expect(api("/chat")).rejects.toMatchObject({
      status: 422,
      message: "Unprocessable Entity",
    });
  });

  it("aborts after 60s and reports a timeout with status 0", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url: string, init: RequestInit) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener("abort", () =>
              reject(new DOMException("aborted", "AbortError")),
            );
          }),
      ),
    );

    const result = api("/chat");
    const assertion = expect(result).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining("longer than usual"),
    });
    await vi.advanceTimersByTimeAsync(60_000);
    await assertion;
  });

  it("reports an unreachable server with status 0", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("down")));

    await expect(api("/health")).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining("Can't reach the server"),
    });
  });
});

describe("apiUpload", () => {
  it("leaves Content-Type to the browser and sends the Bearer token", async () => {
    setToken("tok-up");
    const fetchMock = vi.fn().mockResolvedValue(json({ id: 1 }));
    vi.stubGlobal("fetch", fetchMock);

    await apiUpload("/documents", new FormData());

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.headers).toEqual({ Authorization: "Bearer tok-up" });
  });
});
