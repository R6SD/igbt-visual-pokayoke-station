import { useCallback, useEffect, useRef, useState } from "react"
import type { EngineerAuthResult } from "@/components/EngineerAuthModal"
import {
  ENGINEER_SESSION_KEY,
  IDLE_LOCK_MS,
  type Role,
  type StoredEngineerSession,
} from "@/types/station"

export function readStoredSession(): StoredEngineerSession | null {
  try {
    const raw = window.sessionStorage.getItem(ENGINEER_SESSION_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<StoredEngineerSession>
    if (
      typeof parsed.token !== "string" ||
      !parsed.token ||
      typeof parsed.expiresAt !== "number" ||
      typeof parsed.lastActiveAt !== "number"
    ) {
      window.sessionStorage.removeItem(ENGINEER_SESSION_KEY)
      return null
    }
    const idleLimit =
      typeof parsed.idleTimeoutMs === "number" && parsed.idleTimeoutMs > 0 ? parsed.idleTimeoutMs : IDLE_LOCK_MS
    const now = Date.now()
    if (now >= parsed.expiresAt || now - parsed.lastActiveAt >= idleLimit) {
      window.sessionStorage.removeItem(ENGINEER_SESSION_KEY)
      return null
    }
    return {
      token: parsed.token,
      expiresAt: parsed.expiresAt,
      lastActiveAt: parsed.lastActiveAt,
      idleTimeoutMs: idleLimit,
    }
  } catch {
    return null
  }
}

export function saveStoredSession(token: string, expiresInSeconds: number): StoredEngineerSession {
  const now = Date.now()
  const ttlMs = Math.max(60_000, (expiresInSeconds || 1800) * 1000)
  const session: StoredEngineerSession = {
    token,
    expiresAt: now + ttlMs,
    lastActiveAt: now,
    idleTimeoutMs: Math.min(IDLE_LOCK_MS, ttlMs),
  }
  try {
    window.sessionStorage.setItem(ENGINEER_SESSION_KEY, JSON.stringify(session))
  } catch {
    /* 忽略隐私模式 sessionStorage 异常 */
  }
  return session
}

export function touchStoredSession(now: number): void {
  try {
    const raw = window.sessionStorage.getItem(ENGINEER_SESSION_KEY)
    if (!raw) return
    const parsed = JSON.parse(raw) as StoredEngineerSession
    parsed.lastActiveAt = now
    window.sessionStorage.setItem(ENGINEER_SESSION_KEY, JSON.stringify(parsed))
  } catch {
    /* 忽略 sessionStorage 异常 */
  }
}

export function clearStoredSession(): void {
  try {
    window.sessionStorage.removeItem(ENGINEER_SESSION_KEY)
  } catch {
    /* 忽略 sessionStorage 异常 */
  }
}

interface UseEngineerSessionOptions {
  flash: (message: string) => void
  onBeforeLock: () => void
  onAfterAuthenticate: () => void
}

export function useEngineerSession({
  flash,
  onBeforeLock,
  onAfterAuthenticate,
}: UseEngineerSessionOptions) {
  const [engineerSession, setEngineerSession] = useState<StoredEngineerSession | null>(() => readStoredSession())
  const role: Role = engineerSession ? "engineer" : "operator"
  const adminToken = engineerSession?.token || ""

  const [authModalOpen, setAuthModalOpen] = useState(false)
  const loginTriggerRef = useRef<HTMLButtonElement | null>(null)
  const engineerEntryFocusRef = useRef<HTMLButtonElement | null>(null)
  const shouldFocusEngineerRef = useRef(false)
  const lastActiveRef = useRef<number>(0)
  const roleRef = useRef<Role>(role)
  const adminTokenRef = useRef<string>(adminToken)

  const flashRef = useRef(flash)
  const onBeforeLockRef = useRef(onBeforeLock)
  const onAfterAuthenticateRef = useRef(onAfterAuthenticate)

  useEffect(() => {
    roleRef.current = role
  }, [role])

  useEffect(() => {
    adminTokenRef.current = adminToken
  }, [adminToken])

  useEffect(() => {
    flashRef.current = flash
  }, [flash])

  useEffect(() => {
    onBeforeLockRef.current = onBeforeLock
  }, [onBeforeLock])

  useEffect(() => {
    onAfterAuthenticateRef.current = onAfterAuthenticate
  }, [onAfterAuthenticate])

  useEffect(() => {
    if (role !== "engineer" || !shouldFocusEngineerRef.current) return
    shouldFocusEngineerRef.current = false
    const raf = window.requestAnimationFrame(() => {
      engineerEntryFocusRef.current?.focus()
    })
    return () => window.cancelAnimationFrame(raf)
  }, [role])

  const lockEngineerSession = useCallback((reason?: string) => {
    clearStoredSession()
    adminTokenRef.current = ""
    roleRef.current = "operator"
    onBeforeLockRef.current()
    setEngineerSession(null)
    if (reason) flashRef.current(reason)
  }, [])

  useEffect(() => {
    if (!engineerSession) return

    lastActiveRef.current = Math.max(lastActiveRef.current, engineerSession.lastActiveAt || Date.now())

    let lastTouchWrite = 0
    const markActivity = () => {
      const now = Date.now()
      lastActiveRef.current = now
      if (now - lastTouchWrite >= 15_000) {
        lastTouchWrite = now
        touchStoredSession(now)
      }
    }

    const activityEvents: (keyof WindowEventMap)[] = [
      "pointerdown",
      "keydown",
      "mousemove",
      "scroll",
      "touchstart",
    ]
    activityEvents.forEach((ev) => window.addEventListener(ev, markActivity, { passive: true }))

    const checkInterval = window.setInterval(() => {
      const now = Date.now()
      const stored = readStoredSession()
      if (stored && stored.token === engineerSession.token && stored.lastActiveAt > lastActiveRef.current) {
        lastActiveRef.current = stored.lastActiveAt
      }
      if (now - lastActiveRef.current >= engineerSession.idleTimeoutMs || now >= engineerSession.expiresAt) {
        lockEngineerSession("会话超时锁定")
      }
    }, 15_000)

    return () => {
      activityEvents.forEach((ev) => window.removeEventListener(ev, markActivity))
      window.clearInterval(checkInterval)
    }
  }, [engineerSession, lockEngineerSession])

  const handleAuthenticated = useCallback(({ adminToken: verifiedToken, expiresInSeconds }: EngineerAuthResult) => {
    const stored = saveStoredSession(verifiedToken, expiresInSeconds)
    lastActiveRef.current = stored.lastActiveAt
    adminTokenRef.current = stored.token
    roleRef.current = "engineer"
    shouldFocusEngineerRef.current = true
    setEngineerSession(stored)
    setAuthModalOpen(false)
    onAfterAuthenticateRef.current()
  }, [])

  return {
    engineerSession,
    role,
    adminToken,
    roleRef,
    adminTokenRef,
    authModalOpen,
    setAuthModalOpen,
    loginTriggerRef,
    engineerEntryFocusRef,
    lockEngineerSession,
    handleAuthenticated,
  }
}
