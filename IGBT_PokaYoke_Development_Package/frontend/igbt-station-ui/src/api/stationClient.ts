import type { Data } from "@/lib/station"

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = "ApiError"
    this.status = status
  }
}

export class RequestTimeoutError extends Error {
  constructor(message = "请求超时") {
    super(message)
    this.name = "RequestTimeoutError"
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError"
}

export async function api<T = Data>(
  path: string,
  options: RequestInit = {},
  token = "",
  timeoutMs?: number
): Promise<T> {
  const headers = new Headers(options.headers)
  if (token) headers.set("X-Admin-Token", token)

  let controller: AbortController | null = null
  let timeoutId: number | null = null
  let onExternalAbort: (() => void) | null = null
  let timedOut = false
  const externalSignal = options.signal

  if (timeoutMs && timeoutMs > 0) {
    controller = new AbortController()
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort()
      } else {
        onExternalAbort = () => controller?.abort()
        externalSignal.addEventListener("abort", onExternalAbort, { once: true })
      }
    }
    timeoutId = window.setTimeout(() => {
      timedOut = true
      controller?.abort()
    }, timeoutMs)
  }

  try {
    const response = await fetch(path, {
      ...options,
      headers,
      signal: controller ? controller.signal : externalSignal,
    })
    if (!response.ok) {
      let reason = `HTTP ${response.status}`
      try {
        reason = (await response.json()).detail || reason
      } catch (parseErr) {
        if (timedOut && !externalSignal?.aborted) {
          throw new RequestTimeoutError()
        }
        if (externalSignal?.aborted || isAbortError(parseErr)) {
          throw parseErr
        }
      }
      throw new ApiError(String(reason), response.status)
    }
    return (await response.json()) as T
  } catch (err) {
    if (timedOut && !externalSignal?.aborted) {
      throw new RequestTimeoutError()
    }
    throw err
  } finally {
    if (timeoutId !== null) window.clearTimeout(timeoutId)
    if (externalSignal && onExternalAbort) {
      externalSignal.removeEventListener("abort", onExternalAbort)
    }
  }
}
