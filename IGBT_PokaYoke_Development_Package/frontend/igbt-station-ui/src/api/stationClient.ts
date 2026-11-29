import type { Data } from "@/lib/station"
import { roiLabels } from "@/types/station"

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

export function formatApiDetail(detail: unknown, fallback: string): string {
  if (detail === null || detail === undefined) return fallback
  if (typeof detail === "string") {
    const trimmed = detail.trim()
    return trimmed || fallback
  }
  if (typeof detail === "number" || typeof detail === "boolean") {
    return String(detail)
  }
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => formatApiDetail(item, ""))
      .filter((s) => s.length > 0)
    return parts.length > 0 ? parts.join("；") : fallback
  }
  if (typeof detail === "object") {
    const obj = detail as Record<string, unknown>
    if (Array.isArray(obj.missing_rois)) {
      const names = obj.missing_rois
        .map((id) => {
          const key = String(id)
          return roiLabels[key] || key
        })
        .filter((s) => s.length > 0)
      return names.length > 0
        ? `请先完成五区标定（缺少：${names.join("、")}）`
        : "请先完成五区标定"
    }
    if (typeof obj.message === "string" && obj.message.trim()) {
      return obj.message.trim()
    }
    if (typeof obj.msg === "string" && obj.msg.trim()) {
      return obj.msg.trim()
    }
    if ("detail" in obj && obj.detail !== detail) {
      const nested = formatApiDetail(obj.detail, "")
      if (nested) return nested
    }
    if (typeof obj.error === "string" && obj.error.trim()) {
      return obj.error.trim()
    }
    try {
      const json = JSON.stringify(detail)
      if (json && json !== "{}") return json
    } catch {
      /* ignore stringify error */
    }
    return fallback
  }
  return fallback
}

type UnauthorizedHandler = (path: string) => void
let unauthorizedHandler: UnauthorizedHandler | null = null

export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void {
  unauthorizedHandler = handler
}

export function handleUnauthorizedResponse(path: string, status: number, hasAdminToken: boolean): void {
  if (status === 401 && hasAdminToken && !path.startsWith("/api/auth/")) {
    unauthorizedHandler?.(path)
  }
}

export async function api<T = Data>(
  path: string,
  options: RequestInit = {},
  token = "",
  timeoutMs?: number
): Promise<T> {
  const headers = new Headers(options.headers)
  if (token) headers.set("X-Admin-Token", token)
  const hasAdminToken = Boolean(token || headers.has("X-Admin-Token"))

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
      handleUnauthorizedResponse(path, response.status, hasAdminToken)
      let reason = `HTTP ${response.status}`
      try {
        const parsed = (await response.json()) as Record<string, unknown> | null
        reason = formatApiDetail(parsed?.detail ?? parsed?.message, reason)
      } catch (parseErr) {
        if (timedOut && !externalSignal?.aborted) {
          throw new RequestTimeoutError()
        }
        if (externalSignal?.aborted || isAbortError(parseErr)) {
          throw parseErr
        }
      }
      throw new ApiError(reason, response.status)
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
