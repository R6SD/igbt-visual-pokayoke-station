import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { StationAlertSlot } from "@/components/StationTopbar"
import { CameraHardwareCard } from "@/features/settings/CameraHardwareCard"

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

describe("StationAlertSlot & CameraHardwareCard", () => {
  it("keeps quiet bell when healthy and opens floating notification center popover on alerts", () => {
    const { rerender } = render(
      <StationAlertSlot
        error=""
        state={{
          work_mode: "debug",
          camera_name: "HD Pro Webcam C920",
        }}
      />
    )
    expect(screen.getByRole("button", { name: "系统通知：暂无告警" })).toBeInTheDocument()

    rerender(
      <StationAlertSlot
        error=""
        state={{
          work_mode: "strict",
          station_identity: {
            ip_drift_detected: true,
            expected_fixed_ip: "192.168.1.50",
            resolved_ip: "192.168.1.99",
          },
          tube_align_failed: true,
          tube_alignment: {
            fail_reason: "PARALLEL_PAIR_NOT_FOUND",
            consecutive_failures: 12,
            condition_number: 1,
            parallel_diff_deg: 0,
          },
          ood_rejected: true,
          ood_reason: "STATE_OOD_UNKNOWN",
          ood_energy: -1.2,
          ood_mahalanobis: 4.8,
          ood_streak: 4,
        }}
      />
    )

    const bellBtn = screen.getByRole("button", { name: "系统通知：3 条待处理告警" })
    expect(bellBtn).toHaveTextContent("3")
    fireEvent.click(bellBtn)

    const dialog = screen.getByRole("dialog", { name: "系统通知中心" })
    expect(dialog).toBeInTheDocument()
    expect(dialog).toHaveTextContent("IP_DRIFT_DETECTED")
    expect(dialog).toHaveTextContent("PARALLEL_PAIR_NOT_FOUND")
    expect(dialog).toHaveTextContent("STATE_OOD_UNKNOWN")

    fireEvent.keyDown(window, { key: "Escape" })
    expect(screen.queryByRole("dialog", { name: "系统通知中心" })).not.toBeInTheDocument()
  })

  it("enumerates physical USB cameras, hides manual device ID input, and posts /api/camera/select", async () => {
    const c920Path = "\\\\?\\usb#vid_046d&pid_082d&mi_00#7&2a3b4c5&0&0000#{guid}\\global"
    const indPath = "\\\\?\\usb#vid_1bcf&pid_2b99&mi_00#8&99aabb0&0&0001#{guid}\\global"

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString()
      if (url.includes("/api/camera/devices")) {
        return mockJson({
          devices: [
            {
              dshow_index: 0,
              friendly_name: "HD Pro Webcam C920",
              device_path: c920Path,
              vid: "046D",
              pid: "082D",
              instance_id: "7&2a3b4c5&0&0000",
              is_usb: true,
              is_virtual: false,
              active: true,
              supported_modes: [
                { width: 1280, height: 720, max_fps: 30, fourcc: "MJPG" },
                { width: 1920, height: 1080, max_fps: 30, fourcc: "MJPG" },
              ],
            },
            {
              dshow_index: 1,
              friendly_name: "USB Industrial Cam 2",
              device_path: indPath,
              vid: "1BCF",
              pid: "2B99",
              instance_id: "8&99aabb0&0&0001",
              is_usb: true,
              is_virtual: false,
              active: false,
              supported_modes: [{ width: 1280, height: 720, max_fps: 25, fourcc: "YUY2" }],
            },
          ],
          active: {
            camera_name: "HD Pro Webcam C920",
            camera_device_id: c920Path,
            camera_device_path: c920Path,
            dshow_index: 0,
            vid: "046D",
            pid: "082D",
            width: 1280,
            height: 720,
            online: true,
            backend: "DSHOW",
          },
        })
      }
      if (url.includes("/api/camera/select") && init?.method === "POST") {
        return mockJson({
          selected: {
            camera_name: "HD Pro Webcam C920",
            camera_device_path: c920Path,
            width: 1920,
            height: 1080,
          },
        })
      }
      return mockJson({})
    })
    vi.stubGlobal("fetch", fetchMock)

    const flash = vi.fn()
    const onSaved = vi.fn()
    render(
      <CameraHardwareCard
        state={{ camera_status: "ONLINE", camera_width: 1280, camera_height: 720 }}
        config={{ camera_width: 1280, camera_height: 720 }}
        token="adm-1"
        mirrorHorizontal={true}
        togglingMirror={false}
        flash={flash}
        onToggleMirror={vi.fn()}
        onSaved={onSaved}
        onNavigate={vi.fn()}
      />
    )

    await act(async () => {
      await flushMicrotasks()
    })

    expect(screen.queryByLabelText("设备编号")).not.toBeInTheDocument()
    expect(screen.getByRole("option", { name: /HD Pro Webcam C920/ })).toBeInTheDocument()
    expect(screen.getByRole("option", { name: /USB Industrial Cam 2/ })).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText("硬件原生分辨率与帧率档位"), { target: { value: "1920x1080" } })
    fireEvent.click(screen.getByRole("button", { name: "应用并绑定相机" }))

    await act(async () => {
      await flushMicrotasks()
    })

    const selectCall = fetchMock.mock.calls.find((c) => String(c[0]).includes("/api/camera/select"))
    expect(selectCall).toBeTruthy()
    const body = JSON.parse(String(selectCall?.[1]?.body))
    expect(body).toEqual({
      device_path: c920Path,
      width: 1920,
      height: 1080,
    })
    expect(onSaved).toHaveBeenCalledTimes(1)

    vi.unstubAllGlobals()
  })
})
