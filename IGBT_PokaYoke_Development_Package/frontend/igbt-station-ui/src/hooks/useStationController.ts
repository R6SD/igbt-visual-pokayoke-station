import { useCallback, useEffect, useRef, useState } from "react"
import { toast } from "sonner"
import { ApiError, api, isAbortError, setUnauthorizedHandler } from "@/api/stationClient"
import type { FilmstripItem } from "@/components/Filmstrip"
import type { RedRabbitStatus } from "@/features/red-rabbit/types"
import { useEngineerSession } from "@/hooks/useEngineerSession"
import type { Data } from "@/lib/station"
import {
  DEFAULT_CAMERA_HEIGHT,
  DEFAULT_CAMERA_WIDTH,
  POLL_TIMEOUT_MS,
  isEditableTarget,
  isInteractiveTarget,
  readStoredThemePreference,
  writeStoredThemePreference,
  type AiStudioTab,
  type AuditTab,
  type ConfirmDialogState,
  type EngineerModule,
  type EngineerSubTab,
  type MonitorInspectorTab,
  type SettingsCategory,
} from "@/types/station"

export function useStationController() {
  const [showShowcase, setShowShowcase] = useState(() => {
    const sp = new URLSearchParams(window.location.search)
    return sp.get("showcase") === "1" || sp.get("page") === "showcase"
  })

  const [activeModule, setActiveModule] = useState<EngineerModule>("monitor")
  const [monitorTab, setMonitorTab] = useState<MonitorInspectorTab>("runtime")
  const [aiTab, setAiTab] = useState<AiStudioTab>("collect")
  const [auditTab, setAuditTab] = useState<AuditTab>("records")
  const [settingsCategory, setSettingsCategory] = useState<SettingsCategory>("camera")
  const [theme, setTheme] = useState<"light" | "dark">(() => readStoredThemePreference())

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    writeStoredThemePreference(theme)
  }, [theme])

  const [currentTime, setCurrentTime] = useState(new Date())
  const [state, setState] = useState<Data>({
    camera_status: "NOT_CONNECTED",
    camera_width: DEFAULT_CAMERA_WIDTH,
    camera_height: DEFAULT_CAMERA_HEIGHT,
    fps: 25,
    view_valid: false,
    label_status: "unknown",
    fsm_state: "WAIT_PART",
    outcome: "WAITING",
    c_timer_ms: 0,
    mirror_horizontal: true,
    view_valid_reasons: ["RUNTIME_NOT_CONNECTED"],
  })
  const [cycles, setCycles] = useState<Data[]>([])
  const [evidence, setEvidence] = useState<Data[]>([])
  const [config, setConfig] = useState<Data>({
    camera_width: DEFAULT_CAMERA_WIDTH,
    camera_height: DEFAULT_CAMERA_HEIGHT,
    rois: {},
    thresholds: {},
  })
  const [history, setHistory] = useState<Data[]>([])
  const [models, setModels] = useState<Data[]>([])
  const [datasetSummary, setDatasetSummary] = useState<Data>({
    total_samples: 0,
    class_counts: {},
    independent_tube_groups: 0,
    ready_to_train: false,
    recent_samples: [],
  })
  const [trainingStatus, setTrainingStatus] = useState<Data>({
    state: "IDLE",
    message: "待启动",
    progress_pct: 0,
    history: [],
  })
  const [trainingError, setTrainingError] = useState("")
  const [storageOverview, setStorageOverview] = useState<Data | null>(null)
  const [storageLoading, setStorageLoading] = useState(false)
  const [storageError, setStorageError] = useState("")
  const [confirmDialog, setConfirmDialog] = useState<ConfirmDialogState | null>(null)
  const [rrAuditOpen, setRrAuditOpen] = useState(false)
  const [connected, setConnected] = useState(false)
  const [error, setError] = useState("")
  const [selectedCycleId, setSelectedCycleId] = useState<string>("")
  const [cycleTimeline, setCycleTimeline] = useState<{
    cycleId: string
    events: Data[]
    loading: boolean
    error: string
  }>({ cycleId: "", events: [], loading: false, error: "" })
  const [refreshing, setRefreshing] = useState(false)
  const [simulating, setSimulating] = useState("")
  const [togglingMirror, setTogglingMirror] = useState(false)
  const [captureShutterSeq, setCaptureShutterSeq] = useState(0)
  const [activeSnapshot, setActiveSnapshot] = useState<FilmstripItem | null>(null)

  const refreshTimerRef = useRef<number | null>(null)
  const selectedCycleRef = useRef<string>(selectedCycleId)
  const refreshSeqRef = useRef(0)
  const manualRefreshSeqRef = useRef<number | null>(null)
  const scheduledInFlightRef = useRef(false)
  const refreshAbortRef = useRef<AbortController | null>(null)
  const eventsReqSeqRef = useRef(0)
  const eventsAbortRef = useRef<AbortController | null>(null)
  const eventsInFlightRef = useRef<{ cycleId: string; explicit: boolean } | null>(null)
  const storageReqSeqRef = useRef(0)
  const storageAbortRef = useRef<AbortController | null>(null)
  const hasInventoryRef = useRef(false)
  const confirmDialogRef = useRef<ConfirmDialogState | null>(confirmDialog)
  const refreshRef = useRef<(forceEngineerFetch?: boolean, scheduled?: boolean) => Promise<void>>(
    async () => {}
  )

  useEffect(() => {
    selectedCycleRef.current = selectedCycleId
  }, [selectedCycleId])

  useEffect(() => {
    confirmDialogRef.current = confirmDialog
  }, [confirmDialog])

  useEffect(() => {
    hasInventoryRef.current = Boolean(
      storageOverview?.business_db && storageOverview.business_db.tables && !storageError
    )
  }, [storageOverview, storageError])

  const isBusinessInventoryAvailable = useCallback(() => hasInventoryRef.current, [])

  const flash = useCallback((message: string) => {
    const clean = String(message || "").trim()
    if (!clean) return
    if (/失败|错误|阻断|拒绝|FORBIDDEN|ERROR|未通过|超时/i.test(clean)) {
      toast.error(clean)
    } else if (/成功|已保存|已删除|已批准|已校准|已完成|已切换|已采集|已重标|已送入|已复位/i.test(clean)) {
      toast.success(clean)
    } else {
      toast(clean)
    }
  }, [])

  const clearSelectedCycle = useCallback(() => {
    selectedCycleRef.current = ""
    setSelectedCycleId("")
    eventsReqSeqRef.current += 1
    eventsInFlightRef.current = null
    eventsAbortRef.current?.abort()
    eventsAbortRef.current = null
    setCycleTimeline({ cycleId: "", events: [], loading: false, error: "" })
  }, [])

  const navigateEngineer = useCallback(
    (nextModule: EngineerModule | "calibrate", subTab?: EngineerSubTab) => {
      if (nextModule === "calibrate") {
        setActiveModule("monitor")
        setMonitorTab("optics")
        return
      }
      setActiveModule(nextModule)
      if (nextModule === "monitor" && (subTab === "runtime" || subTab === "optics")) {
        setMonitorTab(subTab)
      } else if (nextModule === "ai_studio" && (subTab === "collect" || subTab === "inbox" || subTab === "train")) {
        setAiTab(subTab)
      } else if (nextModule === "audit" && (subTab === "records" || subTab === "mes" || subTab === "storage")) {
        setAuditTab(subTab)
      } else if (
        nextModule === "settings" &&
        (subTab === "camera" ||
          subTab === "station_network" ||
          subTab === "evidence_video" ||
          subTab === "safety_mode" ||
          subTab === "history")
      ) {
        setSettingsCategory(subTab)
      }
    },
    []
  )

  const handleBeforeSessionLock = useCallback(() => {
    storageReqSeqRef.current += 1
    storageAbortRef.current?.abort()
    storageAbortRef.current = null
    hasInventoryRef.current = false
    setActiveModule("monitor")
    setMonitorTab("runtime")
    setActiveSnapshot(null)
    setConfirmDialog(null)
    setStorageOverview(null)
    setStorageLoading(false)
    setStorageError("")
    setTrainingError("")
    clearSelectedCycle()
  }, [clearSelectedCycle])

  const handleAfterAuthenticate = useCallback(() => {
    setActiveModule("monitor")
    flash("已进入工程师工作台")
    void refreshRef.current(true)
  }, [flash])

  const {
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
  } = useEngineerSession({
    flash,
    onBeforeLock: handleBeforeSessionLock,
    onAfterAuthenticate: handleAfterAuthenticate,
  })

  useEffect(() => {
    setUnauthorizedHandler(() => {
      if (roleRef.current === "engineer" || adminTokenRef.current) {
        lockEngineerSession("工程师凭证已失效，请重新验证")
        setAuthModalOpen(true)
      }
    })
    return () => setUnauthorizedHandler(null)
  }, [adminTokenRef, lockEngineerSession, roleRef, setAuthModalOpen])

  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 1000)
    return () => {
      clearInterval(timer)
      if (refreshTimerRef.current !== null) {
        window.clearTimeout(refreshTimerRef.current)
      }
      refreshAbortRef.current?.abort()
      eventsAbortRef.current?.abort()
      storageAbortRef.current?.abort()
    }
  }, [])

  const loadCycleEvents = useCallback(
    async (
      id: string,
      opts: { silent?: boolean; onlyIfNoExplicitSelection?: boolean } = {}
    ) => {
      if (!id) {
        if (!selectedCycleRef.current) {
          eventsReqSeqRef.current += 1
          eventsInFlightRef.current = null
          eventsAbortRef.current?.abort()
          eventsAbortRef.current = null
          setCycleTimeline({ cycleId: "", events: [], loading: false, error: "" })
        }
        return
      }
      if (opts.silent && eventsInFlightRef.current) {
        if (eventsInFlightRef.current.explicit || eventsInFlightRef.current.cycleId === id) {
          return
        }
      }

      const reqSeq = ++eventsReqSeqRef.current
      eventsAbortRef.current?.abort()
      const controller = new AbortController()
      eventsAbortRef.current = controller
      eventsInFlightRef.current = { cycleId: id, explicit: !opts.silent }

      if (!opts.silent) {
        setCycleTimeline((prev) => ({
          cycleId: id,
          events: prev.cycleId === id ? prev.events : [],
          loading: true,
          error: "",
        }))
      }

      try {
        const list = await api<Data[]>(
          `/api/cycles/${encodeURIComponent(id)}/events?limit=100`,
          { signal: controller.signal },
          "",
          POLL_TIMEOUT_MS
        )
        if (reqSeq !== eventsReqSeqRef.current || controller.signal.aborted) return
        if (opts.onlyIfNoExplicitSelection && selectedCycleRef.current) return
        if (selectedCycleRef.current && selectedCycleRef.current !== id) return
        setCycleTimeline({ cycleId: id, events: list, loading: false, error: "" })
      } catch (err) {
        if (reqSeq !== eventsReqSeqRef.current || controller.signal.aborted || isAbortError(err)) return
        if (opts.onlyIfNoExplicitSelection && selectedCycleRef.current) return
        if (selectedCycleRef.current && selectedCycleRef.current !== id) return
        const msg = err instanceof Error ? err.message : String(err)
        if (!opts.silent) {
          setCycleTimeline((prev) => ({
            cycleId: id,
            events: prev.cycleId === id ? prev.events : [],
            loading: false,
            error: msg,
          }))
          flash(`加载失败：${msg}`)
        }
      } finally {
        if (eventsAbortRef.current === controller) {
          eventsAbortRef.current = null
        }
        if (reqSeq === eventsReqSeqRef.current) {
          eventsInFlightRef.current = null
        }
      }
    },
    [flash]
  )

  const openEvents = useCallback(
    async (id: string) => {
      selectedCycleRef.current = id
      setSelectedCycleId(id)
      await loadCycleEvents(id, { silent: false })
    },
    [loadCycleEvents]
  )

  const refresh = useCallback(
    async (forceEngineerFetch = false, scheduled = false) => {
      if (scheduled && (scheduledInFlightRef.current || manualRefreshSeqRef.current !== null)) return
      if (!scheduled) {
        refreshAbortRef.current?.abort()
      }

      const seq = ++refreshSeqRef.current
      if (scheduled) {
        scheduledInFlightRef.current = true
      } else {
        manualRefreshSeqRef.current = seq
        if (refreshTimerRef.current !== null) {
          window.clearTimeout(refreshTimerRef.current)
          refreshTimerRef.current = null
        }
        setRefreshing(true)
      }

      const controller = new AbortController()
      refreshAbortRef.current = controller
      const isEngineer = forceEngineerFetch || roleRef.current === "engineer"
      const isCurrent = () => seq === refreshSeqRef.current && !controller.signal.aborted

      try {
        const signalOpt: RequestInit = { signal: controller.signal }

        const statePromise = api<Data>("/api/state", signalOpt, "", POLL_TIMEOUT_MS).then(
          (s) => {
            if (!isCurrent()) return undefined
            setState(s)
            setConnected(true)
            setError("")
            return s
          },
          (err) => {
            if (!isCurrent() || isAbortError(err)) return undefined
            setConnected(false)
            setError(err instanceof Error ? err.message : "服务未连接")
            const offlineFallback = {
              camera_status: "FAULT",
              camera_width: DEFAULT_CAMERA_WIDTH,
              camera_height: DEFAULT_CAMERA_HEIGHT,
              fps: 0,
              view_valid: false,
              label_status: "unknown",
              fsm_state: "FAULT",
              outcome: "FAULT",
              c_timer_ms: 0,
              mirror_horizontal: true,
              view_valid_reasons: ["API_UNAVAILABLE"],
              result_reason: "API_UNAVAILABLE_FAIL_CLOSED",
            }
            setState((prev) => ({
              ...prev,
              ...offlineFallback,
              red_rabbit: prev.red_rabbit,
              mes: prev.mes,
              mes_blocking: prev.mes_blocking,
              mes_block_reason: prev.mes_block_reason,
              hardware_fault_locked: prev.hardware_fault_locked,
            }))
            return undefined
          }
        )

        const cyclesPromise = api<Data[]>("/api/cycles?limit=30", signalOpt, "", POLL_TIMEOUT_MS).then(
          (c) => {
            if (!isCurrent()) return undefined
            setCycles(c)
            return c
          },
          () => undefined
        )

        const evidencePromise = api<Data[]>("/api/evidence?limit=150", signalOpt, "", POLL_TIMEOUT_MS).then(
          (e) => {
            if (isCurrent()) setEvidence(e)
          },
          () => {}
        )

        const tasks: Promise<unknown>[] = [statePromise, cyclesPromise, evidencePromise]

        if (isEngineer) {
          tasks.push(
            api<Data>("/api/config", signalOpt, "", POLL_TIMEOUT_MS).then(
              (cfg) => {
                if (isCurrent()) setConfig(cfg)
              },
              () => {}
            ),
            api<Data[]>("/api/config/history?limit=20", signalOpt, "", POLL_TIMEOUT_MS).then(
              (h) => {
                if (isCurrent()) setHistory(h)
              },
              () => {}
            ),
            api<Data[]>("/api/models?limit=30", signalOpt, "", POLL_TIMEOUT_MS).then(
              (m) => {
                if (isCurrent()) setModels(m)
              },
              () => {}
            ),
            api<Data>("/api/dataset/summary", signalOpt, "", POLL_TIMEOUT_MS).then(
              (ds) => {
                if (isCurrent()) setDatasetSummary(ds)
              },
              () => {}
            ),
            api<Data>("/api/training/status", signalOpt, "", POLL_TIMEOUT_MS).then(
              (tr) => {
                if (!isCurrent()) return
                setTrainingStatus(tr)
                setTrainingError("")
              },
              (err) => {
                if (!isCurrent() || isAbortError(err)) return
                setTrainingError(err instanceof Error ? err.message : "训练状态获取失败")
              }
            ),
            Promise.all([statePromise, cyclesPromise]).then(([latestState, latestCycles]) => {
              if (!isCurrent()) return
              const explicitId = selectedCycleRef.current
              const fallbackId = latestState?.cycle_id || latestCycles?.[0]?.cycle_id
              const targetCycleId = explicitId || fallbackId
              if (targetCycleId) {
                void loadCycleEvents(String(targetCycleId), {
                  silent: true,
                  onlyIfNoExplicitSelection: !explicitId,
                })
              } else if (!explicitId) {
                void loadCycleEvents("")
              }
            })
          )
        }

        await Promise.allSettled(tasks)
      } finally {
        if (scheduled) {
          scheduledInFlightRef.current = false
        }
        if (refreshAbortRef.current === controller) {
          refreshAbortRef.current = null
        }
        if (!scheduled && manualRefreshSeqRef.current === seq) {
          manualRefreshSeqRef.current = null
          if (refreshTimerRef.current !== null) {
            window.clearTimeout(refreshTimerRef.current)
          }
          refreshTimerRef.current = window.setTimeout(() => {
            if (manualRefreshSeqRef.current === null) {
              setRefreshing(false)
            }
            refreshTimerRef.current = null
          }, 220)
        }
      }
    },
    [loadCycleEvents, roleRef]
  )

  useEffect(() => {
    refreshRef.current = refresh
  }, [refresh])

  const loadStorageOverview = useCallback(async () => {
    if (roleRef.current !== "engineer") return
    const sessionToken = adminTokenRef.current
    if (!sessionToken) return

    const reqSeq = ++storageReqSeqRef.current
    storageAbortRef.current?.abort()
    const controller = new AbortController()
    storageAbortRef.current = controller

    setStorageLoading(true)
    setStorageError("")

    const isLatestForSession = () =>
      reqSeq === storageReqSeqRef.current &&
      roleRef.current === "engineer" &&
      adminTokenRef.current === sessionToken &&
      !controller.signal.aborted

    const invalidateInventoryDialog = () => {
      hasInventoryRef.current = false
      if (confirmDialogRef.current?.requiresInventory) {
        setConfirmDialog((cur) => (cur?.requiresInventory ? null : cur))
        flash("统计已失效，请刷新存储统计后重试")
      }
    }

    try {
      const ov = await api<Data>(
        "/api/storage/overview",
        { signal: controller.signal },
        sessionToken,
        POLL_TIMEOUT_MS
      )
      if (!isLatestForSession()) return
      if (ov?.business_db && ov.business_db.tables) {
        hasInventoryRef.current = true
        setStorageOverview(ov)
        setStorageError("")
      } else {
        setStorageOverview(null)
        setStorageError("统计数据不完整")
        invalidateInventoryDialog()
      }
    } catch (err) {
      if (!isLatestForSession() || isAbortError(err)) return
      setStorageOverview(null)
      setStorageError(err instanceof Error ? err.message : "统计获取失败")
      invalidateInventoryDialog()
    } finally {
      if (storageAbortRef.current === controller) {
        storageAbortRef.current = null
      }
      if (
        reqSeq === storageReqSeqRef.current &&
        roleRef.current === "engineer" &&
        adminTokenRef.current === sessionToken
      ) {
        setStorageLoading(false)
      }
    }
  }, [adminTokenRef, flash, roleRef])

  const captureLiveFrame = useCallback(async () => {
    try {
      const res = await api<Data>("/api/camera/capture", { method: "POST" }, adminTokenRef.current)
      setCaptureShutterSeq((n) => n + 1)
      flash(`已抓拍归档 (${res.cycle_id})`)
    } catch (err) {
      flash(`抓拍失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      await refresh()
    }
  }, [adminTokenRef, flash, refresh])

  const toggleAuxRois = useCallback(
    async (show: boolean) => {
      try {
        await api<Data>(
          "/api/camera/auxiliary_rois",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ show }),
          },
          adminTokenRef.current
        )
        flash(show ? "已显示辅助框" : "已隐藏辅助框")
        await refresh(true)
      } catch (err) {
        flash(String(err))
      }
    },
    [adminTokenRef, flash, refresh]
  )

  const toggleMirrorHorizontal = useCallback(
    async (mirror: boolean) => {
      setTogglingMirror(true)
      try {
        const res = await api<Data>(
          "/api/camera/mirror",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ mirror }),
          },
          adminTokenRef.current
        )
        const nextMirror = res.mirror_horizontal !== false
        setState((prev) => ({ ...prev, mirror_horizontal: nextMirror }))
        flash(nextMirror ? "镜像已开启" : "镜像已关闭")
        await refresh(true)
      } catch (err) {
        flash(`镜像切换失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setTogglingMirror(false)
      }
    },
    [adminTokenRef, flash, refresh]
  )

  const switchWorkMode = useCallback(
    async (mode: "debug" | "strict") => {
      try {
        await api<Data>(
          "/api/camera/work_mode",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ work_mode: mode }),
          },
          adminTokenRef.current
        )
        flash(mode === "debug" ? "已切换桌面调试" : "已切换车间严格")
        await refresh(true)
      } catch (err) {
        flash(`切换失败：${err instanceof Error ? err.message : err}`)
      }
    },
    [adminTokenRef, flash, refresh]
  )

  const simulateScenario = useCallback(
    async (scenario: string) => {
      setSimulating(scenario)
      try {
        await api<Data>(
          `/api/runtime/simulate/${encodeURIComponent(scenario)}`,
          { method: "POST" },
          adminTokenRef.current
        )
        await refresh()
      } catch (e) {
        if (
          scenario === "reset" &&
          roleRef.current === "operator" &&
          e instanceof ApiError &&
          (e.status === 401 || e.status === 403)
        ) {
          flash("报警复位需工程师登录")
        } else {
          flash(`执行失败：${e instanceof Error ? e.message : e}`)
        }
      } finally {
        setSimulating("")
      }
    },
    [adminTokenRef, flash, refresh, roleRef]
  )

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (showShowcase || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return
      if (
        authModalOpen ||
        confirmDialog ||
        activeSnapshot ||
        document.querySelector('[role="dialog"], [role="alertdialog"]')
      ) {
        return
      }
      if (e.code === "Space") {
        if (
          roleRef.current !== "engineer" ||
          e.repeat ||
          isInteractiveTarget(e.target) ||
          (activeModule === "ai_studio" && aiTab === "collect")
        ) {
          return
        }
        e.preventDefault()
        void captureLiveFrame()
      } else if (e.key.toLowerCase() === "t") {
        if (e.repeat || isEditableTarget(e.target)) return
        setTheme((cur) => (cur === "light" ? "dark" : "light"))
      }
    }
    window.addEventListener("keydown", handleKeyDown)
    return () => window.removeEventListener("keydown", handleKeyDown)
  }, [showShowcase, authModalOpen, confirmDialog, activeSnapshot, captureLiveFrame, roleRef, activeModule, aiTab])

  useEffect(() => {
    const first = window.setTimeout(() => void refresh(false, true), 0)
    const id = window.setInterval(() => void refresh(false, true), 750)
    return () => {
      window.clearTimeout(first)
      window.clearInterval(id)
    }
  }, [refresh])

  useEffect(() => {
    if (role !== "engineer" || activeModule !== "audit" || auditTab !== "storage") return
    const t = window.setTimeout(() => void loadStorageOverview(), 0)
    return () => window.clearTimeout(t)
  }, [role, activeModule, auditTab, loadStorageOverview])

  const filmstripItems: FilmstripItem[] = cycles.slice(0, 20).map((c) => {
    const imageEv = evidence.find((e) => e.cycle_id === c.cycle_id && e.kind !== "anomaly_video")
    const videoEv = evidence.find((e) => e.cycle_id === c.cycle_id && e.kind === "anomaly_video")
    const vMeta = videoEv?.metadata && typeof videoEv.metadata === "object" ? (videoEv.metadata as Data) : null
    return {
      id: c.cycle_id,
      cycleId: c.cycle_id,
      outcome: c.final_outcome || "WAITING",
      url: imageEv?.url,
      videoUrl: videoEv?.url,
      videoCodec: typeof vMeta?.video_codec === "string" ? vMeta.video_codec : undefined,
      videoContainer: typeof vMeta?.video_container === "string" ? vMeta.video_container : undefined,
      videoMimeType: typeof videoEv?.mime_type === "string" ? videoEv.mime_type : undefined,
      videoFps: typeof vMeta?.video_fps === "number" ? vMeta.video_fps : undefined,
      videoSizeBytes: typeof vMeta?.size_bytes === "number" ? vMeta.size_bytes : undefined,
      timestamp: c.updated_at_utc || c.created_at_utc || "",
      kind: imageEv?.kind || videoEv?.kind,
      pipeColor: c.pipe_color,
      labelStatus: c.initial_label,
      reason: c.result_reason,
    }
  })

  const allSummary =
    state.cycle_summary_all &&
    typeof state.cycle_summary_all === "object" &&
    typeof state.cycle_summary_all.total === "number" &&
    Number.isFinite(state.cycle_summary_all.total)
      ? state.cycle_summary_all
      : null
  const statsScope: "all" | "recent" = allSummary ? "all" : "recent"
  const totalCount = allSummary ? Number(allSummary.total) : cycles.length
  const passCount = allSummary
    ? Number(allSummary.pass || 0)
    : cycles.filter((c) => c.final_outcome === "PASS").length
  const alarmCount = allSummary
    ? Number(allSummary.alarm || 0) + Number(allSummary.fault || 0)
    : cycles.filter((c) => c.final_outcome === "ALARM" || c.final_outcome === "FAULT").length

  const durations = cycles
    .filter((c) => c.final_outcome && c.created_at_utc && c.updated_at_utc)
    .map((c) => (Date.parse(c.updated_at_utc) - Date.parse(c.created_at_utc)) / 1000)
    .filter((d) => Number.isFinite(d) && d > 0 && d < 120)
  const avgTakt = durations.length ? durations.reduce((a, b) => a + b, 0) / durations.length : null

  const displayedCycleId = selectedCycleId || cycleTimeline.cycleId
  const displayedEvents = displayedCycleId && cycleTimeline.cycleId === displayedCycleId ? cycleTimeline.events : []
  const timelineLoading =
    Boolean(selectedCycleId && cycleTimeline.cycleId !== selectedCycleId) ||
    (cycleTimeline.cycleId === displayedCycleId && cycleTimeline.loading)
  const timelineError = cycleTimeline.cycleId === displayedCycleId ? cycleTimeline.error : ""

  const mirrorHorizontal = state.mirror_horizontal !== false
  const workMode: "debug" | "strict" = state.work_mode === "strict" ? "strict" : "debug"
  const isTraining = trainingStatus.state === "TRAINING" || trainingStatus.state === "EXPORTING_ONNX"
  const camW = Number(state.camera_width) || DEFAULT_CAMERA_WIDTH
  const camH = Number(state.camera_height) || DEFAULT_CAMERA_HEIGHT
  const redRabbit = (state.red_rabbit as RedRabbitStatus | undefined) ?? null
  const rrState = redRabbit?.state ?? "PROD_READY"
  const rrBypassed = Boolean(redRabbit?.bypassed_in_debug) && rrState !== "CHALLENGE_HARD_LOCK"
  const rrBadgeTone = rrState === "CHALLENGE_HARD_LOCK" ? "bad" : rrState === "CHALLENGE_REQUIRED" ? "warn" : "ok"
  const rrBadgeLabel =
    rrState === "CHALLENGE_HARD_LOCK"
      ? "红兔硬锁"
      : rrBypassed
        ? "调试免首检"
        : rrState === "CHALLENGE_REQUIRED"
          ? "红兔待检"
          : "红兔合格"

  return {
    showShowcase,
    setShowShowcase,
    role,
    adminToken,
    activeModule,
    setActiveModule,
    monitorTab,
    setMonitorTab,
    aiTab,
    setAiTab,
    auditTab,
    setAuditTab,
    settingsCategory,
    setSettingsCategory,
    navigateEngineer,
    authModalOpen,
    setAuthModalOpen,
    loginTriggerRef,
    engineerEntryFocusRef,
    theme,
    setTheme,
    currentTime,
    state,
    cycles,
    evidence,
    config,
    history,
    models,
    datasetSummary,
    trainingStatus,
    trainingError,
    storageOverview,
    storageLoading,
    storageError,
    isBusinessInventoryAvailable,
    confirmDialog,
    setConfirmDialog,
    rrAuditOpen,
    setRrAuditOpen,
    connected,
    error,
    selectedCycleId,
    refreshing,
    simulating,
    togglingMirror,
    captureShutterSeq,
    activeSnapshot,
    setActiveSnapshot,
    flash,
    loadCycleEvents,
    openEvents,
    clearSelectedCycle,
    refresh,
    loadStorageOverview,
    lockEngineerSession,
    handleAuthenticated,
    captureLiveFrame,
    toggleAuxRois,
    toggleMirrorHorizontal,
    switchWorkMode,
    simulateScenario,
    filmstripItems,
    statsScope,
    totalCount,
    passCount,
    alarmCount,
    avgTakt,
    displayedCycleId,
    displayedEvents,
    timelineLoading,
    timelineError,
    mirrorHorizontal,
    workMode,
    isTraining,
    camW,
    camH,
    redRabbit,
    rrState,
    rrBadgeTone,
    rrBadgeLabel,
  }
}
