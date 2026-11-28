import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { CameraFrame } from "@/components/CameraFrame"

describe("CameraFrame", () => {
  it("falls back to unavailable on stream error, retries after 3000ms with ?_retry=1, and recovers on load", async () => {
    vi.useFakeTimers()

    const { container } = render(
      <CameraFrame
        fill
        src="/api/camera/stream"
        alt="16:9 全景实时目检画面"
        emptyTitle="等待相机画面"
        errorTitle="画面不可用"
      />
    )

    const initialImg = screen.getByAltText("16:9 全景实时目检画面")
    expect(initialImg).toHaveAttribute("src", "/api/camera/stream")

    fireEvent.error(initialImg)

    expect(screen.getByRole("status")).toHaveTextContent("画面不可用")
    expect(container.querySelector("img")).toBeNull()

    await act(async () => {
      vi.advanceTimersByTime(2999)
    })
    expect(container.querySelector("img")).toBeNull()

    await act(async () => {
      vi.advanceTimersByTime(1)
    })

    const retryImg = container.querySelector("img")
    expect(retryImg).not.toBeNull()
    expect(retryImg).toHaveAttribute("src", "/api/camera/stream?_retry=1")

    fireEvent.load(retryImg as HTMLImageElement)

    expect(screen.queryByRole("status")).not.toBeInTheDocument()
    const recoveredImg = screen.getByAltText("16:9 全景实时目检画面")
    expect(recoveredImg).toHaveAttribute("src", "/api/camera/stream?_retry=1")
  })
})
