import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { EngineerAuthModal } from "@/components/EngineerAuthModal"

function mockJsonResponse(body: Record<string, unknown>, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  })
}

async function flushMicrotasks(rounds = 4) {
  for (let i = 0; i < rounds; i++) {
    await Promise.resolve()
  }
}

describe("EngineerAuthModal", () => {
  it("submits passcode and invokes onAuthenticated on valid token response", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/auth/status")) {
        return mockJsonResponse({ auth_configured: true, pin_configured: true })
      }
      if (url.includes("/api/auth/verify")) {
        return mockJsonResponse({
          authenticated: true,
          admin_token: "eng_tok_42",
          expires_in_seconds: 1800,
        })
      }
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const onAuthenticated = vi.fn()
    const onClose = vi.fn()
    render(<EngineerAuthModal open={true} onClose={onClose} onAuthenticated={onAuthenticated} />)

    await act(async () => {
      await flushMicrotasks()
    })

    const input = screen.getByLabelText("登录口令")
    fireEvent.change(input, { target: { value: "889900" } })

    const form = input.closest("form")
    expect(form).not.toBeNull()
    await act(async () => {
      fireEvent.submit(form as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(onAuthenticated).toHaveBeenCalledTimes(1)
    expect(onAuthenticated).toHaveBeenCalledWith({
      adminToken: "eng_tok_42",
      expiresInSeconds: 1800,
    })
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/auth/verify",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ passcode: "889900" }),
      })
    )
  })

  it("enforces HTTP 429 Retry-After lockout countdown and re-enables submit after expiry", async () => {
    vi.useFakeTimers()

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/auth/status")) {
        return mockJsonResponse({ auth_configured: true, pin_configured: true })
      }
      if (url.includes("/api/auth/verify")) {
        return mockJsonResponse({ detail: "AUTH_RATE_LIMITED" }, 429, { "Retry-After": "12" })
      }
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const onAuthenticated = vi.fn()
    render(<EngineerAuthModal open={true} onClose={vi.fn()} onAuthenticated={onAuthenticated} />)

    await act(async () => {
      await flushMicrotasks()
    })

    const input = screen.getByLabelText("登录口令")
    fireEvent.change(input, { target: { value: "wrong" } })
    const form = input.closest("form") as HTMLFormElement

    await act(async () => {
      fireEvent.submit(form)
      await flushMicrotasks()
    })

    expect(screen.getByRole("alert")).toHaveTextContent("尝试次数过多，请等待 12 秒后重试")
    const submitBtn = screen.getByRole("button", { name: /锁定中 \(12s\)/ })
    expect(submitBtn).toBeDisabled()

    await act(async () => {
      vi.advanceTimersByTime(3000)
      await flushMicrotasks()
    })
    expect(screen.getByRole("alert")).toHaveTextContent("尝试次数过多，请等待 9 秒后重试")
    expect(screen.getByRole("button", { name: /锁定中 \(9s\)/ })).toBeDisabled()

    await act(async () => {
      vi.advanceTimersByTime(9000)
      await flushMicrotasks()
    })
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "登录" })).toBeEnabled()
    expect(onAuthenticated).not.toHaveBeenCalled()
  })
})
