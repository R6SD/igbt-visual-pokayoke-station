import { useCallback, useEffect, useState } from "react"
import { RefreshCw, ShieldAlert, Video, VolumeX } from "lucide-react"
import { api } from "@/api/stationClient"
import { Input } from "@/components/ui/input"
import {
  defaultEvidencePolicy,
  lineNamePresets,
  rateControlOptions,
  videoCodecOptions,
  videoContainerOptions,
  videoFpsOptions,
  type FfmpegCapabilities,
  type NetworkIdentitySnapshot,
  type StationEvidencePolicy,
} from "@/types/station"

interface EvidencePolicyResponse {
  policy?: Partial<StationEvidencePolicy>
  network?: Partial<NetworkIdentitySnapshot>
  ffmpeg?: Partial<FfmpegCapabilities>
}

interface NetworkRefreshResponse {
  network?: Partial<NetworkIdentitySnapshot>
  ffmpeg?: Partial<FfmpegCapabilities>
}

function pickPolicyFields(
  src: Partial<StationEvidencePolicy>,
  base: StationEvidencePolicy
): StationEvidencePolicy {
  return {
    line_name: src.line_name ?? base.line_name,
    station_id: src.station_id ?? base.station_id,
    operator_id: src.operator_id ?? base.operator_id,
    bound_adapter_mac: src.bound_adapter_mac ?? base.bound_adapter_mac,
    enforce_fixed_ip: src.enforce_fixed_ip ?? base.enforce_fixed_ip,
    expected_fixed_ip: src.expected_fixed_ip ?? base.expected_fixed_ip,
    watermark_enabled: src.watermark_enabled ?? base.watermark_enabled,
    wm_show_timestamp: src.wm_show_timestamp ?? base.wm_show_timestamp,
    wm_show_lan_ip: src.wm_show_lan_ip ?? base.wm_show_lan_ip,
    wm_show_line_station: src.wm_show_line_station ?? base.wm_show_line_station,
    wm_show_operator_id: src.wm_show_operator_id ?? base.wm_show_operator_id,
    wm_show_cycle_lot: src.wm_show_cycle_lot ?? base.wm_show_cycle_lot,
    wm_show_reason: src.wm_show_reason ?? base.wm_show_reason,
    retain_raw_frames: src.retain_raw_frames ?? base.retain_raw_frames,
    video_enabled: src.video_enabled ?? base.video_enabled,
    video_container: src.video_container ?? base.video_container,
    video_codec: src.video_codec ?? base.video_codec,
    video_fps: src.video_fps ?? base.video_fps,
    rate_control_mode: src.rate_control_mode ?? base.rate_control_mode,
    crf: src.crf ?? base.crf,
    target_bitrate_kbps: src.target_bitrate_kbps ?? base.target_bitrate_kbps,
    max_bitrate_kbps: src.max_bitrate_kbps ?? base.max_bitrate_kbps,
    disable_audio: true,
  }
}

function estimateClipSizeMb(policy: StationEvidencePolicy): string {
  const durationSec = 7
  const kbps =
    policy.rate_control_mode === "crf"
      ? Math.max(220, Math.round((38 - policy.crf) * 48 * (policy.video_fps >= 25 ? 1.4 : 1.0)))
      : policy.target_bitrate_kbps
  const mb = (kbps * durationSec) / 8 / 1024
  return mb.toFixed(2)
}

export function EvidencePolicyCard({
  token,
  flash,
  onSaved,
}: {
  token: string
  flash: (s: string) => void
  onSaved: () => void | Promise<void>
}) {
  const [policy, setPolicy] = useState<StationEvidencePolicy>(defaultEvidencePolicy)
  const [network, setNetwork] = useState<NetworkIdentitySnapshot>({
    adapters: [],
    resolved_ip: "127.0.0.1",
    resolved_mac: "",
    resolved_adapter_name: "",
    ip_drift_detected: false,
    expected_fixed_ip: "",
    enforce_fixed_ip: false,
  })
  const [ffmpeg, setFfmpeg] = useState<FfmpegCapabilities>({
    available: false,
    executable_path: "",
    version_line: "",
    encoders: [],
  })
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [refreshingNet, setRefreshingNet] = useState(false)
  const [loadError, setLoadError] = useState("")

  const applyServerSnapshot = useCallback((res: EvidencePolicyResponse) => {
    if (res.policy) {
      setPolicy((prev) => pickPolicyFields(res.policy!, prev))
    }
    if (res.network) {
      setNetwork((prev) => ({
        ...prev,
        ...res.network,
        adapters: Array.isArray(res.network?.adapters) ? res.network.adapters : prev.adapters,
      }))
    }
    if (res.ffmpeg) {
      setFfmpeg((prev) => ({
        ...prev,
        ...res.ffmpeg,
        encoders: Array.isArray(res.ffmpeg?.encoders) ? res.ffmpeg.encoders : prev.encoders,
      }))
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    void api<EvidencePolicyResponse>("/api/evidence/policy", { signal: controller.signal }, token)
      .then((res) => {
        if (!active) return
        applyServerSnapshot(res)
        setLoadError("")
      })
      .catch((err) => {
        if (!active || (err instanceof DOMException && err.name === "AbortError")) return
        setLoadError(err instanceof Error ? err.message : "策略加载失败")
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
      controller.abort()
    }
  }, [token, applyServerSnapshot])

  const handleRefreshNetwork = async () => {
    setRefreshingNet(true)
    try {
      const res = await api<NetworkRefreshResponse>("/api/system/network", {}, token)
      applyServerSnapshot(res)
      flash(`已刷新本机局域网 IP：${res.network?.resolved_ip || network.resolved_ip}`)
    } catch (err) {
      flash(`网卡刷新失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setRefreshingNet(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const payload = pickPolicyFields(
        {
          ...policy,
          line_name: policy.line_name.trim() || "一线",
          station_id: policy.station_id.trim() || "ST-01",
          operator_id: policy.operator_id.trim() || "OP_STATION_01",
        },
        defaultEvidencePolicy
      )
      const res = await api<EvidencePolicyResponse>(
        "/api/evidence/policy",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        token
      )
      applyServerSnapshot(res)
      flash("工位身份、水印与视频归档策略已保存")
      await onSaved()
    } catch (err) {
      flash(`保存策略失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      setSaving(false)
    }
  }

  const watermarkToggleItems: [keyof StationEvidencePolicy, string][] = [
    ["wm_show_timestamp", "时间戳(ms)"],
    ["wm_show_lan_ip", "局域网 IP"],
    ["wm_show_line_station", "线体/工位"],
    ["wm_show_operator_id", "作业员工号"],
    ["wm_show_cycle_lot", "周期/批次"],
    ["wm_show_reason", "触发原因"],
  ]

  return (
    <section className="inspector-section" aria-label="身份水印与视频归档策略">
      <div className="inspector-section-head">
        <h3>
          <Video size={16} aria-hidden="true" style={{ display: "inline", marginRight: "6px" }} />
          身份 · 水印 · 无声视频
        </h3>
        <button
          type="button"
          className="btn ghost sm"
          disabled={refreshingNet}
          onClick={() => void handleRefreshNetwork()}
        >
          <RefreshCw size={14} aria-hidden="true" />
          刷新 IP
        </button>
      </div>

      {loadError && (
        <div className="evidence-hint-row" role="status">
          <span>策略同步提示：{loadError}</span>
        </div>
      )}

      <div className="field">
        <label htmlFor="policy-line-name">所属产线</label>
        <div className="evidence-chips" role="group" aria-label="预设产线选择">
          {lineNamePresets.map((preset) => (
            <button
              key={preset}
              type="button"
              className={`sim-btn ${policy.line_name === preset ? "busy" : ""}`}
              onClick={() => setPolicy((p) => ({ ...p, line_name: preset }))}
            >
              {preset}
            </button>
          ))}
        </div>
        <Input
          id="policy-line-name"
          value={policy.line_name}
          placeholder="如 一线 / 二线 / 三线"
          onChange={(e) => setPolicy((p) => ({ ...p, line_name: e.target.value }))}
        />
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div className="field">
          <label htmlFor="policy-station-id">工位编号</label>
          <Input
            id="policy-station-id"
            value={policy.station_id}
            placeholder="ST-01"
            className="mono"
            onChange={(e) => setPolicy((p) => ({ ...p, station_id: e.target.value }))}
          />
        </div>
        <div className="field">
          <label htmlFor="policy-operator-id">作业员工号</label>
          <Input
            id="policy-operator-id"
            value={policy.operator_id}
            placeholder="OP_STATION_01"
            className="mono"
            onChange={(e) => setPolicy((p) => ({ ...p, operator_id: e.target.value }))}
          />
        </div>
      </div>

      <div className="field">
        <label htmlFor="policy-adapter-mac">本机局域网 IP 识别</label>
        <div className="evidence-hint-row">
          <span className="mono">IP: {network.resolved_ip || "127.0.0.1"}</span>
          {network.ip_drift_detected ? (
            <span className="tag bad">
              <ShieldAlert size={14} aria-hidden="true" />
              IP 漂移
            </span>
          ) : (
            <span className="tag ok">已锁定在线</span>
          )}
        </div>
        <select
          id="policy-adapter-mac"
          className="rr-input rr-select mono"
          value={policy.bound_adapter_mac}
          onChange={(e) => setPolicy((p) => ({ ...p, bound_adapter_mac: e.target.value }))}
        >
          <option value="">自动筛选物理局域网网卡</option>
          {network.adapters.map((ad) => (
            <option key={`${ad.mac}-${ad.ipv4}`} value={ad.mac}>
              {ad.ipv4} · {ad.description || ad.name} ({ad.mac}){ad.is_virtual ? " [虚拟]" : ""}
            </option>
          ))}
        </select>
      </div>

      <div className="toggle-row">
        <div className="toggle-copy">
          <b>固定 IP 漂移告警</b>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={policy.enforce_fixed_ip}
          aria-label="固定 IP 漂移告警开关"
          className={`studio-switch ${policy.enforce_fixed_ip ? "on" : ""}`}
          onClick={() =>
            setPolicy((p) => ({
              ...p,
              enforce_fixed_ip: !p.enforce_fixed_ip,
              expected_fixed_ip: p.expected_fixed_ip || network.resolved_ip,
            }))
          }
        >
          <span className="studio-switch-thumb" />
        </button>
      </div>

      {policy.enforce_fixed_ip && (
        <div className="field">
          <label htmlFor="policy-expected-ip">预期固定局域网 IPv4</label>
          <Input
            id="policy-expected-ip"
            value={policy.expected_fixed_ip}
            placeholder={network.resolved_ip || "192.168.1.100"}
            className="mono"
            onChange={(e) => setPolicy((p) => ({ ...p, expected_fixed_ip: e.target.value }))}
          />
        </div>
      )}

      <div className="toggle-row">
        <div className="toggle-copy">
          <b>证据画面烧录防伪水印</b>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={policy.watermark_enabled}
          aria-label="证据画面水印开关"
          className={`studio-switch ${policy.watermark_enabled ? "on" : ""}`}
          onClick={() => setPolicy((p) => ({ ...p, watermark_enabled: !p.watermark_enabled }))}
        >
          <span className="studio-switch-thumb" />
        </button>
      </div>

      {policy.watermark_enabled && (
        <div className="evidence-chips" role="group" aria-label="水印显示字段">
          {watermarkToggleItems.map(([fieldKey, label]) => {
            const active = Boolean(policy[fieldKey])
            return (
              <button
                key={fieldKey}
                type="button"
                aria-pressed={active}
                className={`evidence-chip ${active ? "on" : ""}`}
                onClick={() => setPolicy((p) => ({ ...p, [fieldKey]: !active }))}
              >
                {label}
              </button>
            )
          })}
        </div>
      )}

      <div className="toggle-row">
        <div className="toggle-copy">
          <b>双保留连拍无水印原图</b>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={policy.retain_raw_frames}
          aria-label="双保留无水印原图开关"
          className={`studio-switch ${policy.retain_raw_frames ? "on" : ""}`}
          onClick={() => setPolicy((p) => ({ ...p, retain_raw_frames: !p.retain_raw_frames }))}
        >
          <span className="studio-switch-thumb" />
        </button>
      </div>

      <div className="toggle-row">
        <div className="toggle-copy">
          <b>报警连拍自动合成纯视频</b>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={policy.video_enabled}
          aria-label="报警视频自动归档开关"
          className={`studio-switch ${policy.video_enabled ? "on" : ""}`}
          onClick={() => setPolicy((p) => ({ ...p, video_enabled: !p.video_enabled }))}
        >
          <span className="studio-switch-thumb" />
        </button>
      </div>

      <div className="toggle-row" title="出于车间隐私与合规规定，视频音轨已永久禁用 (-an)">
        <div className="toggle-copy">
          <b>
            <VolumeX size={16} aria-hidden="true" />
            音频录制与编码
          </b>
        </div>
        <span className="tag plain mono">已永久禁用 (-an)</span>
      </div>

      {policy.video_enabled && (
        <>
          <div className="field">
            <label>封装容器格式</label>
            <div className="evidence-chips" role="group" aria-label="视频封装容器">
              {videoContainerOptions.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  aria-pressed={policy.video_container === c.id}
                  className={`sim-btn ${policy.video_container === c.id ? "busy" : ""}`}
                  onClick={() => setPolicy((p) => ({ ...p, video_container: c.id }))}
                >
                  {c.label}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <label htmlFor="policy-video-codec">视频压缩编码器</label>
            <select
              id="policy-video-codec"
              className="rr-input rr-select"
              value={policy.video_codec}
              onChange={(e) =>
                setPolicy((p) => ({ ...p, video_codec: e.target.value as StationEvidencePolicy["video_codec"] }))
              }
            >
              {videoCodecOptions.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <div className="evidence-hint-row">
              <span>
                {ffmpeg.available
                  ? `FFmpeg 已就绪 (${ffmpeg.encoders.slice(0, 4).join(", ") || "可用"})`
                  : "未检测到本机 FFmpeg，将自动降级保留连拍图片"}
              </span>
            </div>
          </div>

          <div className="field">
            <label>保存帧率 (FPS)</label>
            <div className="grid grid-cols-4 gap-2" role="group" aria-label="视频保存帧率">
              {videoFpsOptions.map((fpsVal) => (
                <button
                  key={fpsVal}
                  type="button"
                  aria-pressed={policy.video_fps === fpsVal}
                  className={`sim-btn mono ${policy.video_fps === fpsVal ? "busy" : ""}`}
                  onClick={() => setPolicy((p) => ({ ...p, video_fps: fpsVal }))}
                >
                  {fpsVal} FPS
                </button>
              ))}
            </div>
            {policy.video_fps === 30 && (
              <div className="evidence-hint-row">
                <span>30 FPS 档位将以 25 FPS 满帧采集前 2s/后 2s 环形缓冲并输出 30 FPS 封装流</span>
              </div>
            )}
          </div>

          <div className="field">
            <label>码率控制模式</label>
            <div className="grid grid-cols-3 gap-2" role="group" aria-label="码率控制模式">
              {rateControlOptions.map((rc) => (
                <button
                  key={rc.id}
                  type="button"
                  aria-pressed={policy.rate_control_mode === rc.id}
                  className={`sim-btn ${policy.rate_control_mode === rc.id ? "busy" : ""}`}
                  onClick={() => setPolicy((p) => ({ ...p, rate_control_mode: rc.id }))}
                >
                  {rc.label}
                </button>
              ))}
            </div>
          </div>

          {policy.rate_control_mode === "crf" ? (
            <div className="field">
              <label htmlFor="policy-crf">画质参数 CRF（越小越清晰）</label>
              <div className="evidence-range-row">
                <input
                  id="policy-crf"
                  type="range"
                  min={16}
                  max={35}
                  step={1}
                  value={policy.crf}
                  onChange={(e) => setPolicy((p) => ({ ...p, crf: Number(e.target.value) }))}
                />
                <span className="mono">{policy.crf}</span>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4">
              <div className="field">
                <label htmlFor="policy-target-kbps">目标码率 (kbps)</label>
                <Input
                  id="policy-target-kbps"
                  type="number"
                  min={150}
                  max={12000}
                  step={50}
                  value={policy.target_bitrate_kbps}
                  className="mono"
                  onChange={(e) =>
                    setPolicy((p) => {
                      const nextTarget = Math.max(150, Number(e.target.value) || 600)
                      return {
                        ...p,
                        target_bitrate_kbps: nextTarget,
                        max_bitrate_kbps: Math.max(nextTarget, p.max_bitrate_kbps),
                      }
                    })
                  }
                />
              </div>
              <div className="field">
                <label htmlFor="policy-max-kbps">峰值上限 (kbps)</label>
                <Input
                  id="policy-max-kbps"
                  type="number"
                  min={200}
                  max={20000}
                  step={50}
                  value={policy.max_bitrate_kbps}
                  className="mono"
                  onChange={(e) =>
                    setPolicy((p) => ({
                      ...p,
                      max_bitrate_kbps: Math.max(200, Number(e.target.value) || 1200),
                    }))
                  }
                />
              </div>
            </div>
          )}

          <div className="evidence-hint-row">
            <span className="mono">约 {estimateClipSizeMb(policy)} MB / 次报警（7 秒短片预估）</span>
          </div>
        </>
      )}

      <button
        type="button"
        className="btn block"
        disabled={loading || saving}
        onClick={() => void handleSave()}
      >
        {saving ? "保存中…" : "保存身份与视频策略"}
      </button>
    </section>
  )
}
