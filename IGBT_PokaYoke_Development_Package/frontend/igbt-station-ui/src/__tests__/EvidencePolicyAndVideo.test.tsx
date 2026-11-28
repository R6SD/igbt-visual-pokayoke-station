import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { SnapshotModal } from "@/components/StationModals"
import { EvidencePolicyCard } from "@/features/settings/EvidencePolicyCard"

function mockJson(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

async function flushMicrotasks(rounds = 4) {
  for (let i = 0; i < rounds; i++) {
    await Promise.resolve()
  }
}

describe("EvidencePolicyCard & SnapshotModal video playback", () => {
  it("loads policy, enforces locked disabled audio, and submits line/fps changes", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString()
      if (url.includes("/api/evidence/policy") && (!init || init.method === undefined || init.method === "GET")) {
        return mockJson({
          policy: {
            line_name: "一线",
            station_id: "ST-01",
            operator_id: "OP_01",
            bound_adapter_mac: "",
            enforce_fixed_ip: false,
            expected_fixed_ip: "",
            watermark_enabled: true,
            wm_show_timestamp: true,
            wm_show_lan_ip: true,
            wm_show_line_station: true,
            wm_show_operator_id: true,
            wm_show_cycle_lot: true,
            wm_show_reason: true,
            retain_raw_frames: true,
            video_enabled: true,
            video_container: "fmp4",
            video_codec: "auto_h264",
            video_fps: 5,
            rate_control_mode: "crf",
            crf: 23,
            target_bitrate_kbps: 600,
            max_bitrate_kbps: 1200,
            disable_audio: true,
            updated_at_utc: "2026-11-28T17:00:00Z",
            changed_by: "engineer",
          },
          network: {
            adapters: [
              {
                name: "Ethernet",
                description: "Realtek PCIe",
                mac: "AA:BB:CC:DD:EE:01",
                ipv4: "192.168.1.50",
                has_gateway: true,
                is_private_lan: true,
                is_virtual: false,
              },
            ],
            resolved_ip: "192.168.1.50",
            resolved_mac: "AA:BB:CC:DD:EE:01",
            resolved_adapter_name: "Ethernet",
            ip_drift_detected: false,
            expected_fixed_ip: "",
            enforce_fixed_ip: false,
          },
          ffmpeg: {
            available: true,
            executable_path: "ffmpeg.exe",
            version_line: "ffmpeg version 8.0.1",
            encoders: ["h264_mf", "libx264"],
          },
        })
      }
      if (url.includes("/api/evidence/policy") && init?.method === "PUT") {
        const sent = JSON.parse(String(init.body))
        return mockJson({ policy: sent })
      }
      return mockJson({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const flash = vi.fn()
    const onSaved = vi.fn()

    render(<EvidencePolicyCard token="adm-1" flash={flash} onSaved={onSaved} />)
    await act(async () => {
      await flushMicrotasks()
    })

    expect(screen.getByText("已永久禁用 (-an)")).toBeInTheDocument()
    expect(screen.getByText("IP: 192.168.1.50")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "二线" }))
    fireEvent.click(screen.getByRole("button", { name: "30 FPS" }))
    fireEvent.click(screen.getByRole("button", { name: "保存身份与视频策略" }))

    await act(async () => {
      await flushMicrotasks()
    })

    const putCall = fetchMock.mock.calls.find((c) => c[1]?.method === "PUT")
    expect(putCall).toBeTruthy()
    const body = JSON.parse(String(putCall?.[1]?.body))
    expect(body.line_name).toBe("二线")
    expect(body.video_fps).toBe(30)
    expect(body.disable_audio).toBe(true)
    expect("changed_by" in body).toBe(false)
    expect("updated_at_utc" in body).toBe(false)
    expect(onSaved).toHaveBeenCalledTimes(1)

    vi.unstubAllGlobals()
  })

  it("renders native muted video player in SnapshotModal when videoUrl is present", () => {
    render(
      <SnapshotModal
        item={{
          id: "CYC_VID_1",
          cycleId: "CYC_VID_1",
          outcome: "ALARM",
          url: "/api/evidence/EV_IMG/file",
          videoUrl: "/api/evidence/EV_VID/file",
          videoCodec: "h264_mf",
          videoFps: 30,
          videoSizeBytes: 204800,
          timestamp: "2026-11-28T15:00:00Z",
          pipeColor: "yellow",
          labelStatus: "complete",
          reason: "LABEL_NOT_HANDLED",
        }}
        onClose={vi.fn()}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "无声取证视频" }))
    const videoEl = document.querySelector("video")
    expect(videoEl).not.toBeNull()
    expect(videoEl?.getAttribute("src")).toBe("/api/evidence/EV_VID/file")
    expect(videoEl?.muted).toBe(true)
    expect(screen.getByText(/30 FPS · 无声音轨 \(-an\)/)).toBeInTheDocument()
  })
})
