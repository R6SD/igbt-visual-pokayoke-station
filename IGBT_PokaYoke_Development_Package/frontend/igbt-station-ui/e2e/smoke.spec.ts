import { expect, test, type Page } from "@playwright/test"

const ONE_BY_ONE_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
  "base64"
)

interface MockStateOptions {
  outcome?: string
  fsm_state?: string
  result_reason?: string
  camera_status?: string
  alarm_latched?: boolean
  rrState?: "PROD_READY" | "CHALLENGE_REQUIRED" | "CHALLENGE_HARD_LOCK"
  rrSession?: Record<string, unknown> | null
  mesOverrides?: Record<string, unknown>
}

function buildStationPayload(opts: MockStateOptions = {}) {
  const rrState = opts.rrState ?? "PROD_READY"
  const rrBlocking = rrState !== "PROD_READY"
  const mes = {
    enabled: false,
    connected: false,
    blocking: false,
    recall_locked: false,
    offline_locked: false,
    block_reason: "",
    degradation_mode: "DISABLED",
    whitelist: { approved: false, max_tubes: 50, remaining_tubes: 50, remaining_ms: 1800000 },
    recall: { locked: false, status: "", lot_id: "", work_order_id: "", reason: "", affected_keys: [], triggered_at_ms: 0 },
    ...(opts.mesOverrides ?? {}),
  }
  return {
    camera_status: opts.camera_status ?? "ONLINE",
    camera_width: 1280,
    camera_height: 720,
    fps: 25.0,
    view_valid: true,
    quality_ok: true,
    pipe_color: "yellow",
    label_status: opts.outcome === "ALARM" ? "complete" : "crossed_out",
    fsm_state: opts.fsm_state ?? (opts.outcome === "ALARM" ? "ALARM" : "PASS"),
    outcome: opts.outcome ?? "PASS",
    result_reason: opts.result_reason ?? (opts.outcome === "ALARM" ? "INITIAL_LABEL_ABSENT" : "A_CROSSED_OUT"),
    alarm_latched: opts.alarm_latched ?? (opts.outcome === "ALARM"),
    bare_hand_violation: false,
    bare_hand_detected: false,
    glove_compliant: true,
    left_grip_active: true,
    right_grip_active: true,
    c_timer_ms: 0,
    mirror_horizontal: true,
    live_stream_url: "/api/camera/stream",
    live_crop_url: "/api/camera/stream_crop",
    red_rabbit: {
      station_id: "STATION_01",
      strict_enabled: true,
      state: rrState,
      blocking: rrBlocking,
      hard_locked: rrState === "CHALLENGE_HARD_LOCK",
      trigger_reason: rrState === "CHALLENGE_HARD_LOCK" ? "CRITICAL_NG_MISSED_AS_PASS" : "COLD_BOOT",
      active_lot_id: "LOT_E2E_01",
      required_ok_count: 1,
      required_ng_count: 2,
      interval_ms: 14400000,
      session_timeout_ms: 300000,
      now_ms: 1795900000000,
      session: opts.rrSession ?? null,
    },
    red_rabbit_blocking: rrBlocking,
    hal_dio: { configured: false, hardware_ready: false, fault_locked: false },
    hardware_fault_locked: false,
    mes,
    mes_blocking: Boolean(mes.enabled && mes.blocking),
    mes_recall_locked: Boolean(mes.enabled && mes.recall_locked),
    mes_offline_locked: Boolean(mes.enabled && mes.offline_locked),
    mes_block_reason: String(mes.block_reason || ""),
    cycle_summary_all: { total: 10, pass: 9, alarm: 1, view_invalid: 0, waiting: 0, fault: 0 },
  }
}

async function installBaseMocks(
  page: Page,
  stateProvider: () => Record<string, unknown>,
  extraRoutes?: (url: string, method: string, body: string) => { status?: number; json?: unknown; contentType?: string; raw?: Buffer; headers?: Record<string, string> } | null
) {
  await page.route("**/api/**", async (route) => {
    const req = route.request()
    const url = req.url()
    const method = req.method()
    const postData = req.postData() || ""

    if (extraRoutes) {
      const handled = extraRoutes(url, method, postData)
      if (handled) {
        if (handled.raw !== undefined) {
          await route.fulfill({
            status: handled.status ?? 200,
            headers: handled.headers,
            contentType: handled.contentType ?? "application/octet-stream",
            body: handled.raw,
          })
          return
        }
        await route.fulfill({
          status: handled.status ?? 200,
          headers: handled.headers,
          contentType: "application/json",
          body: JSON.stringify(handled.json ?? {}),
        })
        return
      }
    }

    if (url.includes("/api/state")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(stateProvider()) })
      return
    }
    if (url.includes("/api/camera/stream_crop") || url.includes("/api/camera/stream")) {
      await route.fulfill({ status: 200, contentType: "image/png", body: ONE_BY_ONE_PNG })
      return
    }
    if (url.includes("/api/cycles") || url.includes("/api/evidence") || url.includes("/api/config/history") || url.includes("/api/models")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" })
      return
    }
    if (url.includes("/api/auth/status")) {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ auth_configured: true, pin_configured: true }) })
      return
    }
    if (url.includes("/api/auth/verify")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ authenticated: true, admin_token: "e2e_tok", expires_in_seconds: 1800 }),
      })
      return
    }
    if (url.includes("/api/red_rabbit/audit")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          chain_verification: { valid: true, checked_rows: 1, broken_seq: null, latest_hash: "001122334455" },
          lock_audit: [],
          recent_sessions: [],
          samples: [],
        }),
      })
      return
    }
    if (url.includes("/api/training/status")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ state: "IDLE", message: "待启动", progress_pct: 0, history: [] }),
      })
      return
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: "{}" })
  })
}

test.describe("IGBT Station E2E Smoke", () => {
  test("1. handles PASS to ALARM latch transition", async ({ page }) => {
    let phase: "PASS" | "ALARM" = "PASS"
    await installBaseMocks(page, () =>
      phase === "PASS"
        ? buildStationPayload({ outcome: "PASS", fsm_state: "PASS", result_reason: "A_CROSSED_OUT" })
        : buildStationPayload({ outcome: "ALARM", fsm_state: "ALARM", result_reason: "INITIAL_LABEL_ABSENT", alarm_latched: true })
    )

    await page.goto("/")
    const andon = page.getByRole("region", { name: "工位判定状态" })
    await expect(andon).toContainText("放行")
    await expect(andon).toContainText("合格放行")

    phase = "ALARM"
    await expect(andon).toContainText("报警", { timeout: 5000 })
    await expect(andon).toContainText("防呆报警闭锁")
    await expect(page.getByRole("button", { name: "报警复位" })).toBeVisible()
  })

  test("2. blocks dismissal of Red Rabbit CHALLENGE_REQUIRED and starts challenge session", async ({ page }) => {
    let startedSession: Record<string, unknown> | null = null
    await installBaseMocks(
      page,
      () => buildStationPayload({ rrState: "CHALLENGE_REQUIRED", rrSession: startedSession }),
      (url, method) => {
        if (url.includes("/api/red_rabbit/sessions/start") && method === "POST") {
          startedSession = {
            session_id: "SES_E2E_1",
            trigger_reason: "COLD_BOOT",
            operator_id: "OP_01",
            lot_id: "LOT_E2E_01",
            status: "IN_PROGRESS",
            started_at_ms: 1795900000000,
            timeout_remaining_ms: 240000,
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
          }
          return { status: 200, json: { session: startedSession } }
        }
        return null
      }
    )

    await page.goto("/")
    const overlay = page.getByRole("alertdialog")
    await expect(overlay).toBeVisible()
    await expect(overlay).toContainText("红兔强制挑战点检")

    await page.keyboard.press("Escape")
    await expect(overlay).toBeVisible()

    await overlay.getByRole("button", { name: /开始随机挑战/ }).click()
    await expect(overlay).toContainText("RR-OK-001")
    await expect(overlay.getByRole("button", { name: "扫码锁定" })).toBeVisible()
  })

  test("3. handles Red Rabbit CHALLENGE_HARD_LOCK engineer auth and unlock to PROD_READY", async ({ page }) => {
    let rrState: "CHALLENGE_HARD_LOCK" | "PROD_READY" = "CHALLENGE_HARD_LOCK"
    await installBaseMocks(
      page,
      () => buildStationPayload({ rrState }),
      (url, method) => {
        if (url.includes("/api/red_rabbit/unlock") && method === "POST") {
          rrState = "PROD_READY"
          return { status: 200, json: { state: "PROD_READY" } }
        }
        return null
      }
    )

    await page.goto("/")
    const overlay = page.getByRole("alertdialog")
    await expect(overlay).toContainText("工位已进入硬闭锁（CHALLENGE_HARD_LOCK）")

    await overlay.getByRole("button", { name: /验证工程师 \/ QE 权限以解锁/ }).click()
    const authDialog = page.getByRole("dialog").filter({ has: page.getByRole("heading", { name: "工程师登录" }) })
    await expect(authDialog).toBeVisible()
    await authDialog.getByLabel("登录口令").fill("123456")
    await authDialog.getByRole("button", { name: "登录" }).click()
    await expect(authDialog).toBeHidden()

    await overlay.getByLabel(/排查与整改说明/).fill("已完成金样与光学核检，解除硬锁")
    await overlay.getByRole("button", { name: "写入哈希链审计并退回重新点检" }).click()
    await expect(overlay).toBeHidden({ timeout: 5000 })
  })

  test("4. shows MES offline lock banner and non-dismissible MesRecallOverlay", async ({ page }) => {
    await installBaseMocks(page, () =>
      buildStationPayload({
        outcome: "ALARM",
        fsm_state: "ALARM",
        result_reason: "MES_LOT_HOLD_RECALL",
        mesOverrides: {
          enabled: true,
          connected: false,
          blocking: true,
          recall_locked: true,
          offline_locked: true,
          block_reason: "MES_LOT_HOLD_RECALL",
          degradation_mode: "RECALL_LOCKED",
          recall: {
            locked: true,
            status: "HOLD",
            lot_id: "LOT-RECALL-01",
            work_order_id: "WO-RECALL-01",
            reason: "MES 判定该批次需紧急隔离",
            affected_keys: ["idem-recall-k1"],
            triggered_at_ms: 1795900050000,
          },
        },
      })
    )

    await page.goto("/")
    await expect(page.getByText(/MES 管控闭锁/)).toBeVisible()
    const recallDialog = page.getByRole("dialog", { name: /MES 批次追回硬闭锁/ })
    await expect(recallDialog).toBeVisible()
    await expect(recallDialog).toContainText("LOT-RECALL-01")
    await expect(recallDialog).toContainText("idem-recall-k1")
  })

  test("5. recovers CameraFrame from MJPEG 503 via ?_retry=1 image fetch", async ({ page }) => {
    let sawInitialFail = false
    let sawRetrySuccess = false
    await installBaseMocks(
      page,
      () => buildStationPayload(),
      (url) => {
        if (url.includes("/api/camera/stream") && !url.includes("/api/camera/stream_crop")) {
          if (!url.includes("_retry=1")) {
            sawInitialFail = true
            return {
              status: 503,
              headers: { "Retry-After": "2" },
              json: { detail: "MJPEG_STREAM_LIMIT_REACHED" },
            }
          }
          sawRetrySuccess = true
          return { status: 200, contentType: "image/png", raw: ONE_BY_ONE_PNG }
        }
        return null
      }
    )

    await page.goto("/")
    await expect(page.getByText("画面不可用")).toBeVisible()
    expect(sawInitialFail).toBe(true)

    await expect(page.getByText("画面不可用")).toBeHidden({ timeout: 8000 })
    expect(sawRetrySuccess).toBe(true)
    await expect(page.getByAltText("16:9 全景实时目检画面")).toBeVisible()
  })

  test("6. enforces runtime DOM typography (14/16/24px sizes and 400/600 weights)", async ({ page }) => {
    await installBaseMocks(page, () => buildStationPayload())
    await page.goto("/")
    await expect(page.getByText("晶界智检")).toBeVisible()

    const badNodes = await page.evaluate(() => {
      const allowedSizes = new Set([14, 16, 24])
      const allowedWeights = new Set([400, 600])
      const issues: string[] = []
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT)
      let cur = walker.nextNode()
      while (cur) {
        const el = cur as HTMLElement
        const rect = el.getBoundingClientRect()
        const style = window.getComputedStyle(el)
        const hasOwnText = Array.from(el.childNodes).some(
          (n) => n.nodeType === Node.TEXT_NODE && (n.textContent ?? "").trim().length > 0
        )
        if (
          hasOwnText &&
          !el.classList.contains("sr-only") &&
          rect.width > 0 &&
          rect.height > 0 &&
          style.display !== "none" &&
          style.visibility !== "hidden"
        ) {
          const fs = Math.round(parseFloat(style.fontSize) * 10) / 10
          const fw = Math.round(parseFloat(style.fontWeight))
          if (fs < 14 || !allowedSizes.has(fs) || !allowedWeights.has(fw)) {
            issues.push(`${el.tagName}.${el.className}: fontSize=${style.fontSize}, fontWeight=${style.fontWeight}, text=${el.textContent?.trim().slice(0, 24)}`)
          }
        }
        cur = walker.nextNode()
      }
      return issues
    })

    expect(badNodes).toEqual([])
  })
})
