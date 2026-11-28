import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { RedRabbitOverlay } from "@/features/red-rabbit/RedRabbitOverlay"
import type { RedRabbitStatus } from "@/features/red-rabbit/types"
import type { Data } from "@/lib/station"

function mockJsonResponse(body: Record<string, unknown>, status = 200) {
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

const baseState: Data = {
  camera_status: "ONLINE",
  outcome: "PASS",
  label_status: "crossed_out",
  view_valid: true,
}

const baseAudit = {
  chain_verification: { valid: true, checked_rows: 2, broken_seq: null, latest_hash: "abcdef123456" },
  lock_audit: [],
  recent_sessions: [],
  samples: [],
}

const baseRr: RedRabbitStatus = {
  station_id: "STATION_01",
  strict_enabled: true,
  state: "CHALLENGE_REQUIRED",
  blocking: true,
  hard_locked: false,
  trigger_reason: "COLD_BOOT",
  active_lot_id: "LOT_IGBT_09",
  required_ok_count: 1,
  required_ng_count: 2,
  interval_ms: 14_400_000,
  session_timeout_ms: 300_000,
  now_ms: 1795900000000,
  session: null,
}

describe("RedRabbitOverlay", () => {
  it("stays non-dismissible on CHALLENGE_REQUIRED and starts challenge + arms sample", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/red_rabbit/audit")) {
        return mockJsonResponse(baseAudit)
      }
      if (url.includes("/api/red_rabbit/sessions/start")) {
        return mockJsonResponse({ ok: true })
      }
      if (url.includes("/api/red_rabbit/sessions/SES_1/arm")) {
        return mockJsonResponse({ armed_sample_uid: "RR-OK-001" })
      }
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const onCloseManual = vi.fn()
    const onUpdated = vi.fn()
    const flash = vi.fn()

    const { rerender } = render(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={baseRr}
        adminToken=""
        manualOpen={false}
        onCloseManual={onCloseManual}
        onOpenEngineerAuth={vi.fn()}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    await act(async () => {
      await flushMicrotasks()
    })

    expect(screen.getByRole("alertdialog")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "关闭红兔审计面板" })).not.toBeInTheDocument()

    fireEvent.keyDown(window, { key: "Escape" })
    expect(onCloseManual).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText("作业员工号"), { target: { value: "OP_88" } })
    const startBtn = screen.getByRole("button", { name: /开始随机挑战/ })
    await act(async () => {
      fireEvent.submit(startBtn.closest("form") as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/red_rabbit/sessions/start",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ operator_id: "OP_88", lot_id: "LOT_IGBT_09" }),
      })
    )
    expect(onUpdated).toHaveBeenCalled()

    const inProgressRr: RedRabbitStatus = {
      ...baseRr,
      session: {
        session_id: "SES_1",
        trigger_reason: "COLD_BOOT",
        operator_id: "OP_88",
        lot_id: "LOT_IGBT_09",
        status: "IN_PROGRESS",
        started_at_ms: 1795900000000,
        timeout_remaining_ms: 180_000,
        current_step_index: 0,
        armed_sample_uid: null,
        current_step: {
          step_index: 0,
          sample_uid: "RR-OK-001",
          sample_type: "OK_GOLDEN",
          expected_verdict: "PASS",
          product_family: "IGBT_TO247",
        },
        required_plan: [
          {
            step_index: 0,
            sample_uid: "RR-OK-001",
            sample_type: "OK_GOLDEN",
            expected_verdict: "PASS",
            product_family: "IGBT_TO247",
          },
        ],
      },
    }

    rerender(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={inProgressRr}
        adminToken=""
        manualOpen={false}
        onCloseManual={onCloseManual}
        onOpenEngineerAuth={vi.fn()}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    await act(async () => {
      await flushMicrotasks()
    })

    const scanInput = screen.getByLabelText(/扫码或输入金样唯一条码/)
    fireEvent.change(scanInput, { target: { value: "RR-OK-001" } })
    await act(async () => {
      fireEvent.submit(scanInput.closest("form") as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/red_rabbit/sessions/SES_1/arm",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ sample_uid: "RR-OK-001" }),
      })
    )
  })

  it("enforces engineer auth & >=6-char comment on CHALLENGE_HARD_LOCK unlock", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/red_rabbit/audit")) return mockJsonResponse(baseAudit)
      if (url.includes("/api/red_rabbit/unlock")) return mockJsonResponse({ state: "CHALLENGE_REQUIRED" })
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const onOpenEngineerAuth = vi.fn()
    const onUpdated = vi.fn()
    const flash = vi.fn()

    const hardLockRr: RedRabbitStatus = {
      ...baseRr,
      state: "CHALLENGE_HARD_LOCK",
      blocking: true,
      hard_locked: true,
      trigger_reason: "CRITICAL_NG_MISSED_AS_PASS",
    }

    const { rerender } = render(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={hardLockRr}
        adminToken=""
        manualOpen={false}
        onCloseManual={vi.fn()}
        onOpenEngineerAuth={onOpenEngineerAuth}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: /验证工程师 \/ QE 权限以解锁/ }))
    expect(onOpenEngineerAuth).toHaveBeenCalledTimes(1)

    rerender(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={hardLockRr}
        adminToken="admin_secret_1"
        manualOpen={false}
        onCloseManual={vi.fn()}
        onOpenEngineerAuth={onOpenEngineerAuth}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    await act(async () => {
      await flushMicrotasks()
    })

    const commentBox = screen.getByLabelText(/排查与整改说明/)
    fireEvent.change(commentBox, { target: { value: "太短" } })
    fireEvent.submit(commentBox.closest("form") as HTMLFormElement)
    expect(screen.getByRole("alert")).toHaveTextContent("请填写至少 6 个字符的排查根因与解锁说明")

    fireEvent.change(commentBox, { target: { value: "已清洁偏振片并复检金样" } })
    await act(async () => {
      fireEvent.submit(commentBox.closest("form") as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/red_rabbit/unlock",
      expect.objectContaining({ method: "POST" }),
      // wait: rrRequest passes RequestInit as 2nd arg with Headers object
    )
    const unlockCall = fetchMock.mock.calls.find(([u]) => String(u) === "/api/red_rabbit/unlock")
    expect(unlockCall).toBeDefined()
    const init = unlockCall?.[1] as RequestInit
    expect((init.headers as Headers).get("X-Admin-Token")).toBe("admin_secret_1")
    expect(flash).toHaveBeenCalledWith("硬锁已解除，已退回至红兔重新挑战状态")
    expect(onUpdated).toHaveBeenCalled()
  })

  it("hides blocking overlay when bypassed_in_debug=true and lets engineers switch CHALLENGE_REQUIRED to debug", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes("/api/red_rabbit/audit")) return mockJsonResponse(baseAudit)
      if (url.includes("/api/camera/work_mode")) return mockJsonResponse({ work_mode: "debug" })
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const bypassedRr: RedRabbitStatus = {
      ...baseRr,
      blocking: false,
      debug_bypass_enabled: true,
      bypassed_in_debug: true,
    }

    const onCloseManual = vi.fn()
    const onUpdated = vi.fn()
    const flash = vi.fn()

    const { rerender } = render(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={bypassedRr}
        adminToken="admin_secret_1"
        manualOpen={false}
        onCloseManual={onCloseManual}
        onOpenEngineerAuth={vi.fn()}
        onUpdated={onUpdated}
        flash={flash}
      />
    )
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()

    rerender(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={bypassedRr}
        adminToken="admin_secret_1"
        manualOpen={true}
        onCloseManual={onCloseManual}
        onOpenEngineerAuth={vi.fn()}
        onUpdated={onUpdated}
        flash={flash}
      />
    )
    await act(async () => {
      await flushMicrotasks()
    })
    expect(screen.getByRole("dialog")).toBeInTheDocument()
    expect(screen.getByText(/桌面调试免首检已生效/)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "关闭红兔审计面板" })).toBeInTheDocument()

    rerender(
      <RedRabbitOverlay
        state={baseState}
        redRabbit={baseRr}
        adminToken="admin_secret_1"
        manualOpen={false}
        onCloseManual={onCloseManual}
        onOpenEngineerAuth={vi.fn()}
        onUpdated={onUpdated}
        flash={flash}
      />
    )
    await act(async () => {
      await flushMicrotasks()
    })
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "切至桌面调试" }))
      await flushMicrotasks()
    })

    const modeCall = fetchMock.mock.calls.find(([u]) => String(u) === "/api/camera/work_mode")
    expect(modeCall).toBeDefined()
    expect((modeCall?.[1] as RequestInit).body).toBe(JSON.stringify({ work_mode: "debug" }))
    expect(onUpdated).toHaveBeenCalled()
    expect(flash).toHaveBeenCalledWith("已切至桌面调试模式（免首检）；切回车间严格模式将恢复强制点检")
    vi.unstubAllGlobals()
  })
})
