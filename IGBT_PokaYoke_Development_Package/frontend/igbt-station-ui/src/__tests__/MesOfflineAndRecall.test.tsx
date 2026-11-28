import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { MesOutboxPanel } from "@/features/audit/MesOutboxPanel"
import { MesRecallOverlay } from "@/features/audit/MesRecallOverlay"
import type { MesStatus } from "@/features/audit/types"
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

function makeMesStatus(overrides: Partial<MesStatus> = {}): MesStatus {
  return {
    backend: "http",
    enabled: true,
    connected: false,
    ever_connected: true,
    blocking: true,
    block_reason: "MES_HEARTBEAT_TIMEOUT",
    degradation_mode: "FAIL_CLOSED_LOCKED",
    lot_bound: true,
    signature_valid: true,
    lot_expired: false,
    recall_locked: false,
    offline_locked: true,
    offline_since_ms: 1795900000000,
    offline_elapsed_ms: 65_000,
    last_heartbeat_attempt_ms: 1795900065000,
    last_heartbeat_ok_ms: 1795900000000,
    last_rtt_ms: 12,
    last_heartbeat_error: "HTTP_UNREACHABLE",
    config: {
      enabled: true,
      base_url: "http://127.0.0.1:9000",
      station_id: "STATION_01",
      api_key_configured: false,
      api_key_preview: "",
      heartbeat_path: "/api/mes/v1/heartbeat",
      validate_lot_path: "/api/mes/v1/lots/validate",
      pass_record_path: "/api/mes/v1/pass_records",
      connect_timeout_ms: 1500,
      io_timeout_ms: 3000,
      heartbeat_period_ms: 5000,
      heartbeat_fail_lock_ms: 60000,
      outbox_poll_ms: 1000,
      base_backoff_ms: 1000,
      max_backoff_ms: 60000,
      max_retries: 12,
      whitelist_max_tubes: 50,
      whitelist_max_duration_ms: 1800000,
    },
    active_lot: {
      work_order_id: "WO-47-01",
      lot_id: "LOT-47-A",
      part_number: "IGBT-TO247",
      expected_pipe_color: "yellow",
      lot_status: "ACTIVE",
      signature_sha256: "a".repeat(64),
      signature_valid: true,
      validated_at_ms: 1795900000000,
      expires_at_ms: 1795986400000,
      tube_seq: 12,
      offline_used_count: 0,
      offline_started_at_ms: 1795900000000,
      updated_at_ms: 1795900000000,
    },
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
    outbox_counts: {
      pending: 1,
      in_flight: 0,
      acked: 3,
      dead_letter: 1,
      total: 5,
    },
    ...overrides,
  }
}

describe("MesOutboxPanel and MesRecallOverlay", () => {
  it("displays offline lock state, submits QE whitelist, requeues dead-letter item, and flushes outbox", async () => {
    const status = makeMesStatus()
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.startsWith("/api/mes/outbox?")) {
        return mockJsonResponse({
          status,
          counts: status.outbox_counts,
          items: [
            {
              id: 42,
              idempotency_key: "dead_letter_idem_key_0042",
              cycle_id: "CYC_42",
              work_order_id: "WO-47-01",
              lot_id: "LOT-47-A",
              tube_seq: 12,
              endpoint_path: "/api/mes/v1/pass_records",
              payload: {},
              status: "DEAD_LETTER",
              retry_count: 12,
              next_retry_at_ms: 0,
              last_http_code: 503,
              last_error: "HTTP_503",
              response_body: null,
              created_at_ms: 1795900010000,
              acked_at_ms: null,
            },
          ],
        })
      }
      if (url === "/api/mes/whitelist") return mockJsonResponse({ ok: true })
      if (url === "/api/mes/outbox/42/requeue") return mockJsonResponse({ ok: true })
      if (url === "/api/mes/outbox/flush") return mockJsonResponse({ ok: true })
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const flash = vi.fn()
    const onUpdated = vi.fn()
    const state: Data = { mes: status }

    render(<MesOutboxPanel state={state} token="eng_tok" flash={flash} onUpdated={onUpdated} />)

    await act(async () => {
      await flushMicrotasks()
    })

    expect(screen.getByText("断网 Fail-Closed 锁机")).toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent("当前阻断放行：")
    expect(screen.getByRole("button", { name: "在线核验绑定工单 / Lot" })).toBeDisabled()

    const wlCheckbox = screen.getByLabelText("批准白名单")
    fireEvent.click(wlCheckbox)
    fireEvent.change(screen.getByLabelText(/审批事由/), { target: { value: "核心交换机维护放行" } })
    await act(async () => {
      fireEvent.submit(wlCheckbox.closest("form") as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/mes/whitelist",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          approved: true,
          actor_id: "QE_01",
          actor_role: "QE",
          max_tubes: 50,
          max_duration_minutes: 30,
          reason: "核心交换机维护放行",
        }),
      })
    )

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "重新入队" }))
      await flushMicrotasks()
    })
    expect(fetchMock).toHaveBeenCalledWith("/api/mes/outbox/42/requeue", expect.objectContaining({ method: "POST" }))

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "立即补传对账" }))
      await flushMicrotasks()
    })
    expect(fetchMock).toHaveBeenCalledWith("/api/mes/outbox/flush", expect.objectContaining({ method: "POST" }))
    expect(onUpdated).toHaveBeenCalled()
  })

  it("renders non-dismissible MesRecallOverlay and enforces auth + 4-char explanation to unlock", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === "/api/mes/recall/unlock") {
        return mockJsonResponse({ recall_locked: false })
      }
      return mockJsonResponse({}, 404)
    })
    vi.stubGlobal("fetch", fetchMock)

    const recallMes = makeMesStatus({
      block_reason: "MES_LOT_HOLD_RECALL",
      degradation_mode: "RECALL_LOCKED",
      recall_locked: true,
      recall: {
        locked: true,
        status: "HOLD",
        lot_id: "LOT-47-HOLD",
        work_order_id: "WO-47-99",
        reason: "MES 对账返回 HOLD 冻结，立即拦截",
        affected_keys: ["idem-key-001", "idem-key-002"],
        triggered_at_ms: 1795900050000,
      },
    })

    const onOpenEngineerAuth = vi.fn()
    const onUpdated = vi.fn()
    const flash = vi.fn()

    const { rerender } = render(
      <MesRecallOverlay
        mes={recallMes}
        adminToken=""
        onOpenEngineerAuth={onOpenEngineerAuth}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    expect(screen.getByRole("dialog")).toBeInTheDocument()
    expect(screen.getByText(/MES 批次追回硬闭锁（HOLD 冻结）/)).toBeInTheDocument()
    expect(screen.getByText("idem-key-001")).toBeInTheDocument()
    expect(screen.getByText("idem-key-002")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /先完成工程师\/QE 口令鉴权再解锁/ }))
    expect(onOpenEngineerAuth).toHaveBeenCalledTimes(1)

    rerender(
      <MesRecallOverlay
        mes={recallMes}
        adminToken="qe_token_99"
        onOpenEngineerAuth={onOpenEngineerAuth}
        onUpdated={onUpdated}
        flash={flash}
      />
    )

    const commentInput = screen.getByLabelText(/物理隔离清点与解锁说明/)
    fireEvent.change(commentInput, { target: { value: "短" } })
    fireEvent.submit(commentInput.closest("form") as HTMLFormElement)
    expect(screen.getByText("请填写至少 4 个字符的隔离清点与处置说明").closest('[role="alert"]')).not.toBeNull()

    fireEvent.change(commentInput, { target: { value: "已完成涉事料管物理隔离与 MES 工单复核" } })
    await act(async () => {
      fireEvent.submit(commentInput.closest("form") as HTMLFormElement)
      await flushMicrotasks()
    })

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/mes/recall/unlock",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ "X-Admin-Token": "qe_token_99" }),
      })
    )
    expect(flash).toHaveBeenCalledWith("MES 批次追回硬锁已解除并写入 SHA-256 审计链")
    expect(onUpdated).toHaveBeenCalledTimes(1)
  })
})
