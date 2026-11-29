import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { LazyMotion, domAnimation } from "motion/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { OpticsWorkspace } from "@/features/calibrate/OpticsWorkspace"
import { ErrorGalleryPanel } from "@/features/training/ErrorGalleryPanel"
import { InboxReviewCard } from "@/features/training/InboxReviewCard"
import { readStoredThemePreference } from "@/types/station"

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
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("Darkroom Default, OpticsWorkspace & Active Learning AI Studio", () => {
  it("defaults theme preference to Darkroom Pro dark mode unless light is stored", () => {
    window.localStorage.clear()
    expect(readStoredThemePreference()).toBe("dark")
    window.localStorage.setItem("igbt-ui-theme", "light")
    expect(readStoredThemePreference()).toBe("light")
  })

  it("renders OpticsWorkspace denoise, sharpness, 50/60Hz controls and posts POST /api/camera/optics", async () => {
    const fetchMock = vi.fn(async () =>
      mockJson({ ok: true, denoise_mode: "low_light", sharpness_pct: 15, powerline_hz: 50 })
    )
    vi.stubGlobal("fetch", fetchMock)
    const flash = vi.fn()
    const onSaved = vi.fn(async () => {})

    render(
      <LazyMotion features={domAnimation}>
        <OpticsWorkspace
          state={{
            camera_status: "ONLINE",
            camera_name: "HD Pro Webcam C920",
            denoise_mode: "balanced",
            denoise_ms: 1.24,
            view_valid: true,
            camera_optics: {
              lock_3a: true,
              exposure: -7,
              gain: 0,
              focus: 35,
              sharpness_pct: 15,
              powerline_hz: 50,
              denoise_mode: "balanced",
            },
          }}
          config={{
            camera_device_id: "USB_CAM",
            camera_width: 1280,
            camera_height: 720,
            roi_lock_enabled: false,
            workzone_roi: [0.04, 0.04, 0.96, 0.96],
          }}
          token="admin-tok"
          mirrorHorizontal={true}
          togglingMirror={false}
          flash={flash}
          onSaved={onSaved}
          onToggleAuxRois={vi.fn()}
          onToggleMirror={vi.fn()}
          onNavigate={vi.fn()}
        />
      </LazyMotion>
    )

    expect(screen.getByRole("region", { name: "光学画质与视野工作台" })).toBeInTheDocument()
    expect(screen.queryByAltText("4× 标签特写预览")).not.toBeInTheDocument()
    expect(screen.getByRole("group", { name: "降噪模式选择" })).toBeInTheDocument()
    expect(screen.getByLabelText("硬件锐度百分比")).toBeInTheDocument()
    expect(screen.getByText("固定治具五区严格锁定（可选高级）")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "弱光增强" }))
    await flushMicrotasks()

    const calls = fetchMock.mock.calls.filter((c) => String(c[0]).includes("/api/camera/optics"))
    expect(calls.length).toBeGreaterThanOrEqual(1)
    expect(JSON.parse(String(calls[0][1]?.body))).toEqual({ denoise_mode: "low_light" })
  })

  it("reviews active learning inbox items (approve + dismiss) and relabels holdout errors", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString()
      if (url.includes("/api/dataset/inbox") && (!init || !init.method || init.method === "GET")) {
        return mockJson({
          total: 2,
          items: [
            {
              item_id: "INB_001",
              predicted_label: "complete",
              confidence: 0.56,
              reason: "LOW_CONFIDENCE_GRAY_ZONE",
              pipe_color: "yellow",
              box_xyxy: "",
              captured_at_utc: "2026-11-29T04:00:00Z",
              image_url: "/api/dataset/inbox/INB_001/image",
            },
            {
              item_id: "INB_002",
              predicted_label: "covered",
              confidence: 0.41,
              reason: "OOD_REJECTED",
              pipe_color: "yellow",
              box_xyxy: "",
              captured_at_utc: "2026-11-29T04:00:05Z",
              image_url: "/api/dataset/inbox/INB_002/image",
            },
          ],
        })
      }
      if (url.includes("/api/dataset/inbox/INB_001/approve")) {
        return mockJson({ approved: true, remaining: 1 })
      }
      if (url.includes("/api/dataset/inbox/INB_002") && init?.method === "DELETE") {
        return mockJson({ dismissed: true, remaining: 0 })
      }
      if (url.includes("/api/dataset/sample/SMP_ERR_01/relabel")) {
        return mockJson({ sample_id: "SMP_ERR_01", label: "crossed_out" })
      }
      return mockJson({ ok: true })
    })
    vi.stubGlobal("fetch", fetchMock)
    const flash = vi.fn()
    const onDatasetChanged = vi.fn(async () => {})

    render(
      <>
        <InboxReviewCard
          token="admin-tok"
          flash={flash}
          onDatasetChanged={onDatasetChanged}
        />
        <ErrorGalleryPanel
          config={{ thresholds: { label_min_confidence: 0.85 } }}
          latestRun={{
            holdout_predictions: [
              {
                sample_id: "SMP_ERR_01",
                true_label: "complete",
                pred_label: "crossed_out",
                confidence: 0.62,
                margin: 0.08,
                is_error: true,
                image_url: "/api/dataset/sample/SMP_ERR_01/image",
              },
            ],
          }}
          token="admin-tok"
          flash={flash}
          onSaved={onDatasetChanged}
        />
      </>
    )

    expect(await screen.findByAltText("待审样本 INB_001")).toBeInTheDocument()
    expect(screen.getByAltText("验证样本 SMP_ERR_01")).toBeInTheDocument()

    // Approve top inbox card as crossed_out
    const approveButtons = screen.getAllByRole("button", { name: /划除/ })
    fireEvent.click(approveButtons[0])
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some((c) => String(c[0]).includes("/api/dataset/inbox/INB_001/approve"))
      ).toBe(true)
    })

    // Dismiss second inbox card
    fireEvent.click(screen.getByRole("button", { name: "丢弃 INB_002" }))
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some(
          (c) => String(c[0]).includes("/api/dataset/inbox/INB_002") && c[1]?.method === "DELETE"
        )
      ).toBe(true)
    })

    // One-click relabel in ErrorGalleryPanel
    fireEvent.click(screen.getByRole("button", { name: "改标 已划除" }))
    await waitFor(() => {
      expect(
        fetchMock.mock.calls.some((c) => String(c[0]).includes("/api/dataset/sample/SMP_ERR_01/relabel"))
      ).toBe(true)
    })
  })
})
