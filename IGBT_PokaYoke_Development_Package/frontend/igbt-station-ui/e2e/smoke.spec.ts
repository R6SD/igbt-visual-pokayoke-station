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
  tube_align_failed?: boolean
  ood_rejected?: boolean
  ip_drift?: boolean
}

const DEMO_C920_PATH = "\\\\?\\usb#vid_046d&pid_082d&mi_00#7&2a3b4c5&0&0000#{guid}\\global"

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
    camera_name: "HD Pro Webcam C920",
    camera_device_id: DEMO_C920_PATH,
    camera_device_path: DEMO_C920_PATH,
    camera_width: 1280,
    camera_height: 720,
    fps: 25.0,
    denoise_mode: "balanced",
    denoise_ms: 1.15,
    roi_lock_enabled: false,
    workzone_roi: [0.04, 0.04, 0.96, 0.96],
    camera_optics: {
      lock_3a: true,
      exposure: -7,
      gain: 0,
      focus: 35,
      wb_temperature: 4500,
      backlight_comp: 0,
      sharpness_pct: 15,
      powerline_hz: 50,
      denoise_mode: "balanced",
      calibrated: true,
    },
    hardware_3a: {
      locked: true,
      universal_caps: {
        ok: true,
        sharpness: { supported: true, min: 0, max: 255, step: 1, default: 128, value: 38 },
        powerline: { supported: true, min: 0, max: 2, step: 1, default: 1, value: 1 },
      },
    },
    view_valid: !opts.tube_align_failed,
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
    c_absent_duration_ms: 400,
    mirror_horizontal: true,
    tube_align_failed: Boolean(opts.tube_align_failed),
    tube_alignment: opts.tube_align_failed
      ? { fail_reason: "PARALLEL_PAIR_NOT_FOUND", consecutive_failures: 15, condition_number: 1, parallel_diff_deg: 0 }
      : { status: "ALIGNED", consecutive_failures: 0 },
    ood_rejected: Boolean(opts.ood_rejected),
    ood_reason: opts.ood_rejected ? "STATE_OOD_UNKNOWN" : null,
    ood_energy: opts.ood_rejected ? -1.1 : null,
    ood_mahalanobis: opts.ood_rejected ? 5.2 : null,
    ood_streak: opts.ood_rejected ? 4 : 0,
    station_identity: {
      line_name: "一线",
      station_id: "ST-01",
      operator_id: "OP_01",
      resolved_ip: opts.ip_drift ? "192.168.1.99" : "192.168.1.3",
      resolved_mac: "60:CF:84:84:92:92",
      resolved_adapter_name: "以太网",
      expected_fixed_ip: "192.168.1.3",
      enforce_fixed_ip: Boolean(opts.ip_drift),
      ip_drift_detected: Boolean(opts.ip_drift),
    },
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
    if (url.includes("/api/camera/devices")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          devices: [
            {
              dshow_index: 0,
              friendly_name: "HD Pro Webcam C920",
              device_path: DEMO_C920_PATH,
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
          ],
          active: {
            camera_name: "HD Pro Webcam C920",
            camera_device_id: DEMO_C920_PATH,
            camera_device_path: DEMO_C920_PATH,
            dshow_index: 0,
            vid: "046D",
            pid: "082D",
            width: 1280,
            height: 720,
            online: true,
            backend: "DSHOW",
          },
        }),
      })
      return
    }
    if (url.includes("/api/camera/select") && method === "POST") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          selected: { camera_name: "HD Pro Webcam C920", camera_device_path: DEMO_C920_PATH, width: 1280, height: 720 },
          config: { camera_device_id: DEMO_C920_PATH, camera_width: 1280, camera_height: 720 },
        }),
      })
      return
    }
    if (url.includes("/api/evidence/policy")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          policy: { line_name: "一线", station_id: "ST-01", operator_id: "OP_01", disable_audio: true },
          network: { adapters: [], resolved_ip: "192.168.1.3", resolved_mac: "60:CF:84:84:92:92", ip_drift_detected: false },
          ffmpeg: { available: true, encoders: ["h264_mf", "libx264"] },
        }),
      })
      return
    }
    if (url.includes("/api/camera/stream_crop") || url.includes("/api/camera/stream") || url.includes("/image")) {
      await route.fulfill({ status: 200, contentType: "image/png", body: ONE_BY_ONE_PNG })
      return
    }
    if (url.includes("/api/camera/optics") && method === "POST") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ok: true }) })
      return
    }
    if (url.includes("/api/dataset/inbox") && url.includes("/approve") && method === "POST") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ approved: true, remaining: 1 }) })
      return
    }
    if (url.includes("/api/dataset/inbox/") && method === "DELETE") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ dismissed: true, remaining: 0 }) })
      return
    }
    if (url.includes("/api/dataset/inbox")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          total: 2,
          items: [
            {
              item_id: "INB_E2E_01",
              predicted_label: "complete",
              confidence: 0.56,
              reason: "LOW_CONFIDENCE_GRAY_ZONE",
              pipe_color: "yellow",
              box_xyxy: "",
              captured_at_utc: "2026-11-29T04:00:00Z",
              image_url: "/api/dataset/inbox/INB_E2E_01/image",
            },
          ],
        }),
      })
      return
    }
    if (url.includes("/api/dataset/sample/") && url.includes("/relabel") && method === "POST") {
      await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ sample_id: "SMP_ERR_01", label: "crossed_out" }) })
      return
    }
    if (url.includes("/api/dataset/summary")) {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          total_samples: 32,
          independent_tube_groups: 6,
          ready_to_train: true,
          counts_by_class: { complete: 8, crossed_out: 8, covered: 8, absent: 8 },
        }),
      })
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
        body: JSON.stringify({
          state: "COMPLETED",
          message: "训练已完成",
          progress_pct: 100,
          history: [],
          latest_run: {
            model_version: "v5.1-e2e",
            test_accuracy: 0.96,
            val_accuracy: 0.95,
            holdout_predictions: [
              {
                sample_id: "SMP_ERR_01",
                true_label: "complete",
                pred_label: "crossed_out",
                confidence: 0.61,
                margin: 0.08,
                is_error: true,
                image_url: "/api/dataset/sample/SMP_ERR_01/image",
              },
            ],
          },
        }),
      })
      return
    }
    await route.fulfill({ status: 200, contentType: "application/json", body: "{}" })
  })
}

test.describe("IGBT Station E2E Smoke", () => {
  test("1. handles PASS to ALARM latch transition and stays completely unobstructed when idle", async ({ page }) => {
    let phase: "IDLE" | "PASS" | "ALARM" = "IDLE"
    await installBaseMocks(page, () =>
      phase === "IDLE"
        ? buildStationPayload({ outcome: "WAITING", fsm_state: "WAIT_PART", result_reason: "WAITING_FOR_PART", alarm_latched: false })
        : phase === "PASS"
          ? buildStationPayload({ outcome: "PASS", fsm_state: "PASS", result_reason: "A_CROSSED_OUT" })
          : buildStationPayload({ outcome: "ALARM", fsm_state: "ALARM", result_reason: "INITIAL_LABEL_ABSENT", alarm_latched: true })
    )

    await page.goto("/")
    await expect(page.getByAltText("16:9 全景实时目检画面")).toBeVisible()
    await expect(page.getByText("待检")).toHaveCount(0)
    await expect(page.getByText("标签特写")).toHaveCount(0)
    await expect(page.getByText("手动抓拍")).toHaveCount(0)
    await expect(page.getByText("累计总数")).toHaveCount(0)

    phase = "PASS"
    const andon = page.getByRole("region", { name: "工位判定状态" })
    await expect(andon).toContainText("放行", { timeout: 5000 })
    await expect(andon).toContainText("已划除确认放行")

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
    const authDialog = page.getByRole("dialog").filter({ has: page.getByRole("heading", { name: "进入后台设置" }) })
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
    const bellBtn = page.getByRole("button", { name: /系统通知：1 条待处理告警/ })
    await expect(bellBtn).toBeVisible()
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

  test("7. enforces Zero-CLS (0px panoramic frame shift) under simultaneous system alerts and popover", async ({ page }) => {
    let alertActive = false
    await installBaseMocks(page, () =>
      buildStationPayload(
        alertActive
          ? { tube_align_failed: true, ood_rejected: true, ip_drift: true }
          : {}
      )
    )

    await page.goto("/")
    const frame = page.getByAltText("16:9 全景实时目检画面")
    await expect(frame).toBeVisible()
    const beforeBox = await frame.boundingBox()
    expect(beforeBox).not.toBeNull()

    alertActive = true
    const triggerBtn = page.getByRole("button", { name: "系统通知：3 条待处理告警" })
    await expect(triggerBtn).toBeVisible({ timeout: 5000 })
    await expect(triggerBtn).toContainText("3")

    const afterAlertBox = await frame.boundingBox()
    expect(afterAlertBox).not.toBeNull()
    expect(Math.abs(afterAlertBox!.y - beforeBox!.y)).toBeLessThanOrEqual(0.5)
    expect(Math.abs(afterAlertBox!.height - beforeBox!.height)).toBeLessThanOrEqual(0.5)

    await triggerBtn.click()
    const popover = page.getByRole("dialog", { name: "系统通知中心" })
    await expect(popover).toBeVisible()
    await expect(popover).toContainText("工位局域网 IP 漂移告警")
    await expect(popover).toContainText("料管透视对齐失败阻断")
    await expect(popover).toContainText("未知异常(OOD)门控拒识")

    const afterPopoverBox = await frame.boundingBox()
    expect(Math.abs(afterPopoverBox!.y - beforeBox!.y)).toBeLessThanOrEqual(0.5)
    expect(Math.abs(afterPopoverBox!.height - beforeBox!.height)).toBeLessThanOrEqual(0.5)
  })

  test("8. verifies Darkroom default, Bell center, 4-domain Engineer rail, merged Monitor+Optics scroll, Safety C-timer, and DOM typography", async ({ page }) => {
    await installBaseMocks(page, () => buildStationPayload())
    await page.goto("/")

    const defaultTheme = await page.evaluate(() => document.documentElement.dataset.theme)
    expect(defaultTheme).toBe("dark")

    const collectTypographyViolations = () =>
      page.evaluate(() => {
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
              issues.push(
                `${el.tagName}.${el.className}: fontSize=${style.fontSize}, fontWeight=${style.fontWeight}, text=${el.textContent?.trim().slice(0, 24)}`
              )
            }
          }
          cur = walker.nextNode()
        }
        return issues
      })

    expect(await collectTypographyViolations()).toEqual([])

    await page.getByRole("button", { name: "设置" }).click()
    const authDialog = page.getByRole("dialog").filter({ has: page.getByRole("heading", { name: "进入后台设置" }) })
    await expect(authDialog).toBeVisible()
    await authDialog.getByLabel("登录口令").fill("123456")
    await authDialog.getByRole("button", { name: "登录" }).click()
    await expect(authDialog).toBeHidden()

    const rail = page.getByRole("navigation", { name: "工程师主导航" })
    await expect(rail).toBeVisible()
    for (const title of ["实时监看与画质", "AI 工坊", "追溯审计", "系统设置"]) {
      await expect(rail.getByRole("button", { name: title })).toBeVisible()
    }

    await expect(page.getByRole("region", { name: "工位实时统计" })).toBeVisible()
    await expect(page.getByRole("region", { name: "标签特写置顶区" })).toHaveCount(0)

    await page.getByRole("tab", { name: "画质与视野" }).click()
    await expect(page.getByRole("group", { name: "降噪模式选择" })).toBeVisible()
    await expect(page.getByLabel("硬件锐度百分比")).toBeVisible()
    await expect(page.getByRole("button", { name: "50 Hz" })).toBeVisible()

    const scrollMeta = await page.evaluate(() => {
      const el = document.querySelector(".studio-inspector-body") as HTMLElement | null
      if (!el) return null
      el.scrollTop = el.scrollHeight
      return {
        overflowY: window.getComputedStyle(el).overflowY,
        scrollHeight: el.scrollHeight,
        clientHeight: el.clientHeight,
        scrollTop: el.scrollTop,
      }
    })
    expect(scrollMeta).not.toBeNull()
    expect(scrollMeta!.overflowY).toBe("auto")
    await expect(page.getByRole("region", { name: "有效工作区与免锁框策略" })).toBeVisible()
    await expect(page.getByText("固定治具五区严格锁定（可选高级）")).toBeVisible()
    expect(await collectTypographyViolations()).toEqual([])

    await rail.getByRole("button", { name: "AI 工坊" }).click()
    await expect(page.getByRole("tab", { name: /采集标注/ })).toBeVisible()
    await expect(page.getByRole("tab", { name: /难例审核/ })).toBeVisible()
    await expect(page.getByRole("tab", { name: /训练部署/ })).toBeVisible()

    await page.getByRole("tab", { name: /难例审核/ }).click()
    await expect(page.getByAltText("待审样本 INB_E2E_01")).toBeVisible()

    await page.getByRole("tab", { name: /训练部署/ }).click()
    await expect(page.getByRole("region", { name: "验证集错题与难例画廊" })).toBeVisible()
    await expect(page.getByAltText("验证样本 SMP_ERR_01")).toBeVisible()

    await rail.getByRole("button", { name: "系统设置" }).click()
    await expect(page.getByRole("region", { name: "相机硬件自动识别与绑定" })).toBeVisible()
    await expect(page.getByLabel("设备编号")).toHaveCount(0)
    await expect(page.getByText("HD Pro Webcam C920").first()).toBeVisible()

    await page.getByRole("button", { name: "安全与权限" }).click()
    await expect(page.getByRole("region", { name: "登录与权限管理" })).toBeVisible()
    await expect(page.getByRole("region", { name: "C 类脱落确认智能防抖" })).toBeVisible()
    await expect(page.getByRole("button", { name: "锁定并返回普通监看" })).toBeVisible()

    expect(await collectTypographyViolations()).toEqual([])
  })
})
