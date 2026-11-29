import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { LazyMotion, domAnimation } from "motion/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ApiError, api, formatApiDetail, setUnauthorizedHandler } from "@/api/stationClient"
import { MesOutboxPanel } from "@/features/audit/MesOutboxPanel"
import { MesRecallOverlay } from "@/features/audit/MesRecallOverlay"
import type { MesStatus } from "@/features/audit/types"
import { SnapshotModal } from "@/components/StationModals"
import { OpticsWorkspace } from "@/features/calibrate/OpticsWorkspace"
import { CameraOpticsCard } from "@/features/optics/CameraOpticsCard"
import { EvidencePolicyCard } from "@/features/settings/EvidencePolicyCard"
import { ErrorGalleryPanel } from "@/features/training/ErrorGalleryPanel"
import { InboxReviewCard } from "@/features/training/InboxReviewCard"
import { LabelOodCard } from "@/features/training/LabelOodCard"
import { ModelDeployInspector } from "@/features/training/ModelDeployInspector"
import { useStationController } from "@/hooks/useStationController"
import { guidanceFor, reasonOf } from "@/lib/station"
import { ENGINEER_SESSION_KEY } from "@/types/station"

function mockJson(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

async function flushMicrotasks(rounds = 5) {
  for (let i = 0; i < rounds; i++) {
    await Promise.resolve()
  }
}

afterEach(() => {
  setUnauthorizedHandler(null)
  window.sessionStorage.clear()
  vi.restoreAllMocks()
})

describe("Frontend Bug Audit Regression Suite", () => {
  it("formats API detail strings, missing_rois objects, and generic objects without [object Object]", async () => {
    expect(formatApiDetail("RAW_DETAIL", "fallback")).toBe("RAW_DETAIL")
    expect(
      formatApiDetail({ missing_rois: ["tube_roi", "label_roi", "label_contact_roi"] }, "fallback")
    ).toBe("请先完成五区标定（缺少：料管整体、防呆标签、标签接触）")
    expect(formatApiDetail({ code: "ERR_BAD", count: 2 }, "fallback")).toBe(
      '{"code":"ERR_BAD","count":2}'
    )
    expect(formatApiDetail(null, "默认失败")).toBe("默认失败")

    const fetchMock = vi.fn(async () =>
      mockJson({ detail: { missing_rois: ["left_grip_zone", "right_grip_zone"] } }, 422)
    )
    vi.stubGlobal("fetch", fetchMock)

    await expect(api("/api/config", { method: "PUT" }, "tok")).rejects.toThrowError(
      new ApiError("请先完成五区标定（缺少：左握持区、右握持区）", 422)
    )
  })

  it("triggers 401 unauthorized handler only when X-Admin-Token is sent outside /api/auth/ and locks session in controller", async () => {
    const handler = vi.fn()
    setUnauthorizedHandler(handler)

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url === "/api/auth/verify") return mockJson({ detail: "BAD_PIN" }, 401)
        return mockJson({ detail: "TOKEN_EXPIRED" }, 401)
      })
    )

    // Without token -> should NOT trigger unauthorized handler
    await expect(api("/api/runtime/simulate/reset", { method: "POST" }, "")).rejects.toThrow()
    expect(handler).not.toHaveBeenCalled()

    // Auth endpoint -> should NOT trigger unauthorized handler
    await expect(api("/api/auth/verify", { method: "POST" }, "stale-tok")).rejects.toThrow()
    expect(handler).not.toHaveBeenCalled()

    // Protected endpoint with token -> triggers handler
    await expect(api("/api/config", { method: "PUT" }, "stale-tok")).rejects.toThrow()
    expect(handler).toHaveBeenCalledTimes(1)

    // Controller integration: 401 locks stored engineer session and opens auth modal
    window.sessionStorage.setItem(
      ENGINEER_SESSION_KEY,
      JSON.stringify({
        token: "expired-token",
        expiresAt: Date.now() + 600_000,
        lastActiveAt: Date.now(),
        idleTimeoutMs: 600_000,
      })
    )
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url.startsWith("/api/state")) {
          return mockJson({ camera_status: "ONLINE", outcome: "WAITING", fsm_state: "WAIT_PART" })
        }
        if (url.startsWith("/api/cycles") || url.startsWith("/api/evidence") || url.startsWith("/api/models") || url.startsWith("/api/config/history")) {
          return mockJson([])
        }
        if (url.startsWith("/api/config")) return mockJson({ rois: {}, thresholds: {} })
        if (url.startsWith("/api/dataset/summary")) {
          return mockJson({ total_samples: 0, class_counts: {}, ready_to_train: false })
        }
        if (url.startsWith("/api/training/status")) return mockJson({ state: "IDLE", progress_pct: 0 })
        if (url === "/api/camera/work_mode") return mockJson({ detail: "INVALID_TOKEN" }, 401)
        return mockJson({})
      })
    )

    const { result } = renderHook(() => useStationController())
    expect(result.current.role).toBe("engineer")

    await act(async () => {
      await result.current.switchWorkMode("strict")
    })

    expect(result.current.role).toBe("operator")
    expect(result.current.authModalOpen).toBe(true)
    expect(window.sessionStorage.getItem(ENGINEER_SESSION_KEY)).toBeNull()
  })

  it("ErrorGalleryPanel falls back to 85% when label_min_confidence is null or zero", () => {
    const { container, rerender } = render(
      <ErrorGalleryPanel
        config={{ thresholds: { label_min_confidence: null } }}
        latestRun={null}
        token="adm-1"
        flash={vi.fn()}
        onSaved={vi.fn(async () => {})}
      />
    )
    const slider = screen.getByLabelText("识别置信度门限") as HTMLInputElement
    expect(slider.value).toBe("0.85")
    expect(screen.getByText("85")).toBeInTheDocument()
    expect(container.querySelector(".threshold-slider-card .tag")).toHaveTextContent(/85\s*%/)

    rerender(
      <ErrorGalleryPanel
        config={{ thresholds: { label_min_confidence: 0 } }}
        latestRun={null}
        token="adm-1"
        flash={vi.fn()}
        onSaved={vi.fn(async () => {})}
      />
    )
    expect(slider.value).toBe("0.85")
    expect(container.querySelector(".threshold-slider-card .tag")).toHaveTextContent(/85\s*%/)
  })

  it("EvidencePolicyCard supports clearing and typing VBR bitrate cleanly before clamping on blur/save", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.includes("/api/evidence/policy") && (!init || !init.method || init.method === "GET")) {
        return mockJson({
          policy: {
            line_name: "一线",
            station_id: "ST-01",
            operator_id: "OP_01",
            video_enabled: true,
            rate_control_mode: "vbr",
            target_bitrate_kbps: 600,
            max_bitrate_kbps: 1200,
            disable_audio: true,
          },
          network: { adapters: [], resolved_ip: "192.168.1.50" },
          ffmpeg: { available: true, encoders: ["h264_mf"] },
        })
      }
      if (url.includes("/api/evidence/policy") && init?.method === "PUT") {
        return mockJson({ policy: JSON.parse(String(init.body)) })
      }
      return mockJson({})
    })
    vi.stubGlobal("fetch", fetchMock)

    render(<EvidencePolicyCard token="adm-1" flash={vi.fn()} onSaved={vi.fn()} />)
    await act(async () => {
      await flushMicrotasks()
    })

    const targetInput = screen.getByLabelText("目标码率 (kbps)") as HTMLInputElement
    fireEvent.change(targetInput, { target: { value: "" } })
    expect(targetInput.value).toBe("")

    fireEvent.change(targetInput, { target: { value: "1000" } })
    expect(targetInput.value).toBe("1000")
    fireEvent.blur(targetInput)
    expect(targetInput.value).toBe("1000")

    fireEvent.click(screen.getByRole("button", { name: "保存身份与视频策略" }))
    await act(async () => {
      await flushMicrotasks()
    })

    const putCall = fetchMock.mock.calls.find((c) => c[1]?.method === "PUT")
    expect(putCall).toBeTruthy()
    const body = JSON.parse(String(putCall?.[1]?.body))
    expect(body.target_bitrate_kbps).toBe(1000)
    expect(body.max_bitrate_kbps).toBe(1200)
  })

  it("guards roi_lock_enabled when ROIs are missing, renders 自动 for negative sharpness, and skips Tab commit", async () => {
    const fetchMock = vi.fn(async () => mockJson({ ok: true }))
    vi.stubGlobal("fetch", fetchMock)
    const flash = vi.fn()

    render(
      <LazyMotion features={domAnimation}>
        <OpticsWorkspace
          state={{
            camera_status: "ONLINE",
            camera_name: "C920",
            denoise_ms: 1.0,
            camera_optics: { sharpness_pct: -1, powerline_hz: 50, denoise_mode: "balanced" },
          }}
          config={{ roi_lock_enabled: false, rois: {} }}
          token="adm-1"
          mirrorHorizontal={true}
          togglingMirror={false}
          flash={flash}
          onSaved={vi.fn(async () => {})}
          onToggleAuxRois={vi.fn()}
          onToggleMirror={vi.fn()}
          onNavigate={vi.fn()}
        />
      </LazyMotion>
    )

    expect(screen.getByText(/锐度 自动/)).toBeInTheDocument()

    const slider = screen.getByLabelText("硬件锐度百分比")
    fireEvent.keyUp(slider, { key: "Tab" })
    expect(fetchMock).not.toHaveBeenCalled()

    const roiSwitch = screen.getByRole("switch", { name: "严格校验五区开关" })
    fireEvent.click(roiSwitch)
    expect(flash).toHaveBeenCalledWith("请先在「五区坐标微调画布」完成标定后再启用严格锁定")
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("CameraOpticsCard shows — for offline/sentinel -1 and keeps draftOptics while dragging past 180ms", async () => {
    vi.useFakeTimers()
    const fetchMock = vi.fn(async () => mockJson({ ok: true }))
    vi.stubGlobal("fetch", fetchMock)

    const { rerender } = render(
      <CameraOpticsCard
        state={{
          camera_status: "OFFLINE",
          camera_optics: { lock_3a: true, exposure: -1, gain: -1, focus: -1 },
        }}
        config={{}}
        valid={false}
        token="adm-1"
        flash={vi.fn()}
        onRefresh={vi.fn(async () => {})}
      />
    )
    expect(screen.getByText("曝光 — · 增益 — · 焦距 —")).toBeInTheDocument()

    rerender(
      <CameraOpticsCard
        state={{
          camera_status: "ONLINE",
          camera_optics: { lock_3a: true, exposure: -7, gain: 0, focus: 35 },
        }}
        config={{}}
        valid={true}
        token="adm-1"
        flash={vi.fn()}
        onRefresh={vi.fn(async () => {})}
      />
    )

    const gainSlider = screen.getByLabelText("增益") as HTMLInputElement
    fireEvent.pointerDown(gainSlider)
    fireEvent.change(gainSlider, { target: { value: "64" } })
    expect(gainSlider.value).toBe("64")

    await act(async () => {
      vi.advanceTimersByTime(220)
      await flushMicrotasks()
    })
    // Still dragging -> draftOptics must NOT snap back to server value 0
    expect(gainSlider.value).toBe("64")

    await act(async () => {
      fireEvent.pointerUp(gainSlider)
      await flushMicrotasks()
    })
    expect(gainSlider.value).toBe("0")
  })

  it("defaults resumeFromLatest to false, detects .mkv downloads, handles Inbox 1-4 hotkeys, and formats C timer", async () => {
    render(
      <ModelDeployInspector
        state={{}}
        models={[]}
        trainingStatus={{ state: "IDLE", progress_pct: 0 }}
        isTraining={false}
        readyToTrain={true}
        token="adm-1"
        flash={vi.fn()}
        onSaved={vi.fn(async () => {})}
      />
    )
    expect((screen.getByLabelText("增量微调") as HTMLInputElement).checked).toBe(false)

    const { unmount: unmountModal } = render(
      <SnapshotModal
        item={{
          id: "CYC_MKV_1",
          cycleId: "CYC_MKV_1",
          outcome: "ALARM",
          videoUrl: "/api/evidence/EV_MKV/file",
          videoContainer: "mkv",
          videoMimeType: "video/x-matroska",
          timestamp: "2026-11-29T10:00:00Z",
        }}
        onClose={vi.fn()}
      />
    )
    expect(screen.getByRole("link", { name: "下载视频" })).toHaveAttribute("download", "CYC_MKV_1.mkv")

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/dataset/inbox?")) {
        return mockJson({
          total: 1,
          items: [
            {
              item_id: "INB_HOT_1",
              predicted_label: "complete",
              confidence: 0.55,
              reason: "LOW_CONFIDENCE_GRAY_ZONE",
              pipe_color: "yellow",
              box_xyxy: "",
              captured_at_utc: "2026-11-29T10:00:00Z",
              image_url: "/api/dataset/inbox/INB_HOT_1/image",
            },
          ],
        })
      }
      if (url.includes("/api/dataset/inbox/INB_HOT_1/approve")) {
        return mockJson({ approved: true, remaining: 0 })
      }
      return mockJson({})
    })
    vi.stubGlobal("fetch", fetchMock)

    render(
      <InboxReviewCard
        token="adm-1"
        flash={vi.fn()}
        onDatasetChanged={vi.fn(async () => {})}
      />
    )
    expect(await screen.findByAltText("待审样本 INB_HOT_1")).toBeInTheDocument()

    // Should ignore '2' when SnapshotModal dialog is open
    fireEvent.keyDown(window, { key: "2" })
    expect(
      fetchMock.mock.calls.some((c) => String(c[0]).includes("/approve"))
    ).toBe(false)

    // Unmount SnapshotModal so dialog guard passes, then ignore when typing inside input, then approve on window
    unmountModal()

    const tubeInput = screen.getByLabelText("绑定料管号")
    fireEvent.keyDown(tubeInput, { key: "2" })
    expect(
      fetchMock.mock.calls.some((c) => String(c[0]).includes("/approve"))
    ).toBe(false)

    await act(async () => {
      fireEvent.keyDown(window, { key: "2" })
      await flushMicrotasks()
    })
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some((c) => String(c[0]).includes("/api/dataset/inbox/INB_HOT_1/approve"))
      ).toBe(true)
    })

    expect(reasonOf("C_REMOVED")).toBe("已脱落满 0.4 秒放行")
    expect(reasonOf("C_REMOVED", 800)).toBe("已脱落满 0.8 秒放行")
    expect(guidanceFor({ camera_status: "ONLINE", view_valid: true, c_timer_ms: 250, c_absent_duration_ms: 800 })).toEqual({
      title: "脱落确认 0.2 / 0.8s",
    })
  })

  it("preserves red_rabbit & mes across /api/state timeout, prefers live status in LabelOodCard & MesOutboxPanel, and elevates MesRecallOverlay SelectContent z-index", async () => {
    const rrObj = { state: "CHALLENGE_REQUIRED", blocking: true }
    const mesObj: MesStatus = {
      backend: "http",
      enabled: true,
      connected: true,
      ever_connected: true,
      blocking: false,
      block_reason: "",
      degradation_mode: "ONLINE_BOUND",
      lot_bound: true,
      signature_valid: true,
      lot_expired: false,
      recall_locked: false,
      offline_locked: false,
      offline_since_ms: 0,
      offline_elapsed_ms: 0,
      last_heartbeat_attempt_ms: 0,
      last_heartbeat_ok_ms: 0,
      last_rtt_ms: 5,
      last_heartbeat_error: "",
      config: {
        enabled: true,
        base_url: "http://127.0.0.1:9000",
        station_id: "ST-LIVE",
        api_key_configured: false,
        api_key_preview: "",
        heartbeat_path: "/hb",
        validate_lot_path: "/val",
        pass_record_path: "/pass",
        connect_timeout_ms: 1000,
        io_timeout_ms: 1000,
        heartbeat_period_ms: 5000,
        heartbeat_fail_lock_ms: 60000,
        outbox_poll_ms: 1000,
        base_backoff_ms: 1000,
        max_backoff_ms: 60000,
        max_retries: 10,
        whitelist_max_tubes: 50,
        whitelist_max_duration_ms: 1800000,
      },
      active_lot: null,
      whitelist: {
        approved: false,
        actor_id: "",
        actor_role: "",
        reason: "",
        max_tubes: 50,
        max_duration_ms: 1800000,
        used_tubes: 0,
        remaining_tubes: 50,
        remaining_ms: 1800000,
        approved_at_ms: 0,
      },
      recall: {
        locked: false,
        status: "",
        lot_id: "",
        work_order_id: "",
        reason: "",
        affected_keys: [],
        triggered_at_ms: 0,
      },
      outbox_counts: { pending: 4, in_flight: 0, acked: 9, dead_letter: 0, total: 13 },
    }

    let failState = false
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url.startsWith("/api/state")) {
          if (failState) throw new Error("timeout")
          return mockJson({
            camera_status: "ONLINE",
            outcome: "PASS",
            red_rabbit: rrObj,
            mes: mesObj,
            mes_blocking: false,
            mes_block_reason: "",
            hardware_fault_locked: false,
          })
        }
        if (url.startsWith("/api/cycles") || url.startsWith("/api/evidence")) return mockJson([])
        return mockJson({})
      })
    )

    const { result } = renderHook(() => useStationController())
    await act(async () => {
      await result.current.refresh()
    })
    expect(result.current.state.red_rabbit).toEqual(rrObj)
    expect(result.current.state.mes).toEqual(mesObj)

    failState = true
    await act(async () => {
      await result.current.refresh()
    })
    expect(result.current.state.outcome).toBe("FAULT")
    expect(result.current.state.red_rabbit).toEqual(rrObj)
    expect(result.current.state.mes).toEqual(mesObj)

    // LabelOodCard merges live state.label_ood_classifier and refreshes on model_version change
    const oodFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "/api/models/ood/status") {
        return mockJson({ model_kind: "heuristic", model_version: "v0", backend_mode: "heuristic_fallback" })
      }
      if (url.startsWith("/api/mes/outbox?")) {
        return mockJson({
          status: { ...mesObj, connected: false, degradation_mode: "DISABLED" },
          counts: { pending: 0, in_flight: 0, acked: 0, dead_letter: 0, total: 0 },
          items: [],
        })
      }
      return mockJson({})
    })
    vi.stubGlobal("fetch", oodFetch)

    const { rerender } = render(
      <LabelOodCard
        state={{
          label_ood_classifier: {
            model_kind: "onnx",
            model_version: "v2",
            backend_mode: "onnx_dual_ood",
          },
        }}
        token="adm-1"
        flash={vi.fn()}
        onUpdated={vi.fn()}
      />
    )
    await act(async () => {
      await flushMicrotasks()
    })
    expect(screen.getByText("ONNX 双门控已标定")).toBeInTheDocument()

    const callsBefore = oodFetch.mock.calls.filter((c) => String(c[0]) === "/api/models/ood/status").length
    rerender(
      <LabelOodCard
        state={{
          label_ood_classifier: {
            model_kind: "onnx",
            model_version: "v3",
            backend_mode: "onnx_dual_ood",
          },
        }}
        token="adm-1"
        flash={vi.fn()}
        onUpdated={vi.fn()}
      />
    )
    await act(async () => {
      await flushMicrotasks()
    })
    const callsAfter = oodFetch.mock.calls.filter((c) => String(c[0]) === "/api/models/ood/status").length
    expect(callsAfter).toBe(callsBefore + 1)

    // MesOutboxPanel prefers live state.mes counts over stale outboxResp
    render(<MesOutboxPanel state={{ mes: mesObj }} token="adm-1" flash={vi.fn()} onUpdated={vi.fn()} />)
    await act(async () => {
      await flushMicrotasks()
    })
    expect(screen.getByText("待补传 4")).toBeInTheDocument()
    expect(screen.getByText("已对账 9")).toBeInTheDocument()

    // MesRecallOverlay SelectContent renders with z-80 above z-60 overlay
    const recallMes: MesStatus = {
      ...mesObj,
      recall_locked: true,
      block_reason: "MES_LOT_HOLD_RECALL",
      recall: {
        locked: true,
        status: "HOLD",
        lot_id: "LOT_R1",
        work_order_id: "WO_R1",
        reason: "HOLD",
        affected_keys: [],
        triggered_at_ms: 1795900000000,
      },
    }
    render(
      <MesRecallOverlay
        mes={recallMes}
        adminToken="adm-1"
        onOpenEngineerAuth={vi.fn()}
        onUpdated={vi.fn()}
        flash={vi.fn()}
      />
    )
    fireEvent.click(screen.getByRole("combobox", { name: "签批角色" }))
    const selectContent = document.querySelector('[data-slot="select-content"]') as HTMLElement | null
    expect(selectContent).not.toBeNull()
    expect(selectContent?.className).toContain("z-[80]")
  })
})
