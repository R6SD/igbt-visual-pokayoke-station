import { useCallback, useEffect, useRef, useState } from "react"
import { Camera, Cpu, ImagePlus, Play, Sparkles, Square, Upload, X } from "lucide-react"
import { api } from "@/api/stationClient"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { SampleGalleryCard } from "@/features/collect/SampleGalleryCard"
import type { Data } from "@/lib/station"
import {
  POLL_TIMEOUT_MS,
  parseAutoCapture,
  sampleClassDefs,
  toHeaderValue,
  type AutoCaptureLabel,
  type AutoCaptureState,
  type ConfirmDialogState,
  type EngineerModule,
  type EngineerSubTab,
  type SampleLabel,
} from "@/types/station"

export function CollectInspectorCards({
  mode,
  state,
  cycles,
  datasetSummary,
  counts,
  manualBox,
  externalReloadTick,
  token,
  flash,
  onRefresh,
  onStorageChanged,
  onConfirm,
  onRequestClearAllSamples,
  onSamplesMutated,
  onNavigate,
}: {
  mode: "monitor" | "collect"
  state: Data
  cycles: Data[]
  datasetSummary: Data
  counts: Record<string, number>
  manualBox: [number, number, number, number] | null
  externalReloadTick: number
  token: string
  flash: (s: string) => void
  onRefresh: () => Promise<void>
  onStorageChanged: () => Promise<void>
  onConfirm: (dialog: ConfirmDialogState) => void
  onRequestClearAllSamples: () => void
  onSamplesMutated: () => void
  onNavigate: (module: EngineerModule, subTab?: EngineerSubTab) => void
}) {
  const [pipeColor, setPipeColor] = useState<"yellow" | "blue">("yellow")
  const [tubeGroup, setTubeGroup] = useState("T01")
  const [batchGroup, setBatchGroup] = useState("B01")
  const [capturingClass, setCapturingClass] = useState("")
  const [bootstrapping, setBootstrapping] = useState(false)

  const [autoLabel, setAutoLabel] = useState<AutoCaptureLabel>("complete")
  const [everyNFrames, setEveryNFrames] = useState("10")
  const [maxSamples, setMaxSamples] = useState("200")
  const [autoServerState, setAutoServerState] = useState<AutoCaptureState | null>(null)
  const [autoBusy, setAutoBusy] = useState(false)
  const autoInitializedRef = useRef(false)

  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState("")
  const [uploadLabel, setUploadLabel] = useState<SampleLabel>("complete")
  const [uploadingSample, setUploadingSample] = useState(false)
  const uploadInputRef = useRef<HTMLInputElement | null>(null)
  const uploadFileRef = useRef<File | null>(null)
  const previewUrlRef = useRef("")

  const [file, setFile] = useState<File | null>(null)
  const evidenceFileInputRef = useRef<HTMLInputElement | null>(null)
  const [cycle, setCycle] = useState("")
  const [kind, setKind] = useState("initial_label")
  const [label, setLabel] = useState("complete")
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    if (mode !== "collect" || !token) return
    let cancelled = false
    const controller = new AbortController()
    void api<Data>("/api/dataset/auto_capture", { signal: controller.signal }, token, POLL_TIMEOUT_MS)
      .then((res) => {
        if (cancelled) return
        const parsed = parseAutoCapture(res)
        if (!parsed) return
        setAutoServerState(parsed)
        if (!autoInitializedRef.current) {
          autoInitializedRef.current = true
          setAutoLabel(parsed.label)
          setEveryNFrames(String(parsed.every_n_frames))
          setMaxSamples(String(parsed.max_samples))
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [mode, token])

  const stateAutoCapture = parseAutoCapture(state.auto_capture)
  const effectiveAutoCapture = stateAutoCapture ?? autoServerState
  const autoEnabled = Boolean(effectiveAutoCapture?.enabled)
  const autoCapturedCount = effectiveAutoCapture?.captured_count ?? 0

  const selectUploadFile = useCallback((nextFile: File | null) => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = ""
    }
    uploadFileRef.current = nextFile
    setUploadFile(nextFile)
    if (nextFile) {
      const nextUrl = URL.createObjectURL(nextFile)
      previewUrlRef.current = nextUrl
      setUploadPreviewUrl(nextUrl)
    } else {
      setUploadPreviewUrl("")
    }
  }, [])

  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
        previewUrlRef.current = ""
      }
    }
  }, [])

  const handleToggleAutoCapture = async () => {
    const nextEnabled = !autoEnabled
    const intervalVal = Math.max(1, Math.min(300, Math.round(Number(everyNFrames) || 10)))
    const maxVal = Math.max(1, Math.min(5000, Math.round(Number(maxSamples) || 200)))
    setEveryNFrames(String(intervalVal))
    setMaxSamples(String(maxVal))
    setAutoBusy(true)
    try {
      const res = await api<Data>(
        "/api/dataset/auto_capture",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            enabled: nextEnabled,
            label: autoLabel,
            every_n_frames: intervalVal,
            max_samples: maxVal,
            pipe_color: pipeColor,
            physical_tube_id: tubeGroup.trim() || "UNGROUPED",
          }),
        },
        token
      )
      const parsed = parseAutoCapture(res)
      if (parsed) {
        setAutoServerState(parsed)
      } else {
        setAutoServerState({
          enabled: nextEnabled,
          every_n_frames: intervalVal,
          label: autoLabel,
          pipe_color: pipeColor,
          physical_tube_id: tubeGroup.trim() || "UNGROUPED",
          max_samples: maxVal,
          captured_count: nextEnabled ? 0 : autoCapturedCount,
        })
      }
      flash(nextEnabled ? `已开启跳帧抓拍（每 ${intervalVal} 帧）` : "已停止抓拍")
      await onRefresh()
      onSamplesMutated()
    } catch (err) {
      flash(`跳帧抓拍设置失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setAutoBusy(false)
    }
  }

  const handleQuickCapture = async (targetLabel: SampleLabel, title: string) => {
    setCapturingClass(targetLabel)
    try {
      const res = await api<Data>(
        "/api/dataset/capture",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            label: targetLabel,
            pipe_color: pipeColor,
            physical_tube_id: tubeGroup.trim() || undefined,
            batch_id: batchGroup.trim() || undefined,
            box: manualBox || undefined,
          }),
        },
        token
      )
      flash(`已抓拍 ${title} (${res.sample_id})`)
      await onRefresh()
      onSamplesMutated()
      void onStorageChanged()
    } catch (err) {
      flash(`采集失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setCapturingClass("")
    }
  }

  const handleLocalSampleUpload = async (e: React.FormEvent) => {
    e.preventDefault()
    const submittedFile = uploadFile
    if (!submittedFile) return flash("请选择图片")
    setUploadingSample(true)
    try {
      const res = await api<Data>(
        "/api/dataset/upload",
        {
          method: "POST",
          headers: {
            "Content-Type": submittedFile.type || "image/jpeg",
            "X-Sample-Label": uploadLabel,
            "X-Pipe-Color": pipeColor,
            "X-Tube-Id": toHeaderValue(tubeGroup, "TUBE_UPLOAD_01"),
            "X-Batch-Id": toHeaderValue(batchGroup, "BATCH_UPLOAD"),
          },
          body: submittedFile,
        },
        token
      )
      flash(`已入库 (${res.sample_id || "完成"})`)
      if (uploadFileRef.current === submittedFile) {
        selectUploadFile(null)
        if (uploadInputRef.current) uploadInputRef.current.value = ""
      }
      await onRefresh()
      onSamplesMutated()
      void onStorageChanged()
    } catch (err) {
      flash(`上传失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setUploadingSample(false)
    }
  }

  const handleBootstrapDataset = async () => {
    setBootstrapping(true)
    try {
      const res = await api<Data>("/api/dataset/bootstrap", { method: "POST" }, token)
      flash(`已生成 ${res.bootstrapped_count} 张演示样本`)
      await onRefresh()
      onSamplesMutated()
      void onStorageChanged()
    } catch (err) {
      flash(`生成失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setBootstrapping(false)
    }
  }

  const submitManualEvidence = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) return flash("请选择图片")
    const targetCycle = cycle.trim() || `MANUAL_${Date.now().toString().slice(-6)}`
    setSubmitting(true)
    try {
      await api(
        `/api/cycles/${encodeURIComponent(targetCycle)}/evidence/${kind}`,
        {
          method: "POST",
          headers: {
            "Content-Type": file.type || "image/jpeg",
            "X-Frame-Id": "1",
            "X-Captured-At-Utc": new Date().toISOString(),
            "X-Pipe-Color": pipeColor,
            "X-Operation-Event": "MANUAL_UPLOAD",
            "X-Operator-Anon-Id": "OP_STATION_01",
            "X-Label-Status": label,
            "X-Camera-Metadata": JSON.stringify({
              camera_device_id: state.camera_device_id || "CAM_01",
              resolution: "1280x720",
            }),
          },
          body: file,
        },
        token
      )
      flash(`已归档至 ${targetCycle}`)
      setFile(null)
      if (evidenceFileInputRef.current) evidenceFileInputRef.current.value = ""
      await onRefresh()
      void onStorageChanged()
    } catch (err) {
      flash(`归档失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <>
      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>样本分组</h3>
          <div className="flex items-center gap-2">
            <button
              type="button"
              className="btn ghost sm"
              disabled={bootstrapping}
              onClick={() => void handleBootstrapDataset()}
            >
              <Sparkles size={14} aria-hidden="true" />
              {bootstrapping ? "生成中…" : "演示集"}
            </button>
            <button type="button" className="btn sm" onClick={() => onNavigate("ai_studio", "train")}>
              <Cpu size={14} aria-hidden="true" />
              去训练
            </button>
          </div>
        </div>
        <div className="grid grid-cols-3 gap-4">
          <div className="field">
            <label htmlFor="collect-pipe-color">料管颜色</label>
            <Select value={pipeColor} onValueChange={(v) => setPipeColor(v as "yellow" | "blue")}>
              <SelectTrigger id="collect-pipe-color">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="yellow">黄管</SelectItem>
                <SelectItem value="blue">蓝管</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="field">
            <label htmlFor="collect-tube-group">料管编号</label>
            <Input
              id="collect-tube-group"
              value={tubeGroup}
              onChange={(e) => setTubeGroup(e.target.value)}
              className="mono"
              placeholder="如T01"
            />
          </div>
          <div className="field">
            <label htmlFor="collect-batch-group">批次编号</label>
            <Input
              id="collect-batch-group"
              value={batchGroup}
              onChange={(e) => setBatchGroup(e.target.value)}
              className="mono"
              placeholder="如B01"
            />
          </div>
        </div>
      </section>

      <section className="inspector-section" aria-label="跳帧自动抓拍">
        <div className="inspector-section-head">
          <h3>跳帧自动抓拍</h3>
          <span className={`tag ${autoEnabled ? "pass" : "plain"}`}>
            {autoEnabled ? "抓拍中" : "已停止"}
          </span>
        </div>

        <div className="grid grid-cols-3 gap-4">
          <div className="field">
            <label htmlFor="auto-capture-label">目标类别</label>
            <Select
              value={autoLabel}
              disabled={autoEnabled || autoBusy}
              onValueChange={(v) => setAutoLabel(v as AutoCaptureLabel)}
            >
              <SelectTrigger id="auto-capture-label">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="complete">完整</SelectItem>
                <SelectItem value="crossed_out">已划除</SelectItem>
                <SelectItem value="covered">已遮挡</SelectItem>
                <SelectItem value="absent">已脱落</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <div className="field">
            <label htmlFor="auto-capture-interval">帧间隔</label>
            <Input
              id="auto-capture-interval"
              type="number"
              min="1"
              max="300"
              value={everyNFrames}
              disabled={autoEnabled || autoBusy}
              onChange={(e) => setEveryNFrames(e.target.value)}
              placeholder="默认10"
              className="mono"
            />
          </div>
          <div className="field">
            <label htmlFor="auto-capture-max">张数上限</label>
            <Input
              id="auto-capture-max"
              type="number"
              min="1"
              max="5000"
              value={maxSamples}
              disabled={autoEnabled || autoBusy}
              onChange={(e) => setMaxSamples(e.target.value)}
              placeholder="默认200"
              className="mono"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-4" style={{ alignItems: "stretch" }}>
          <div className="kpi-tile">
            <b className="mono">{autoCapturedCount}</b>
            <span>已抓拍</span>
          </div>
          <button
            type="button"
            className={`btn block ${autoEnabled ? "btn-danger" : ""}`}
            style={{ height: "100%" }}
            disabled={autoBusy}
            onClick={() => void handleToggleAutoCapture()}
          >
            {autoEnabled ? <Square size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
            {autoEnabled ? "停止抓拍" : "开启跳帧抓拍"}
          </button>
        </div>
      </section>

      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>单帧抓拍</h3>
          <span className="tag plain">{manualBox ? "选框裁切" : "自动裁切"}</span>
        </div>
        <div className="grid gap-3">
          {sampleClassDefs.map((item) => (
            <button
              key={item.id}
              type="button"
              disabled={capturingClass !== ""}
              className={`btn ${item.id === "unknown_challenge" ? "ghost" : ""} block`}
              style={{ justifyContent: "space-between" }}
              onClick={() => void handleQuickCapture(item.id, item.short)}
            >
              <span className="flex items-center gap-2">
                <Camera size={16} aria-hidden="true" />
                <span>{capturingClass === item.id ? "抓拍中…" : item.title}</span>
              </span>
              <span className="mono">{counts[item.id] || 0}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="inspector-section">
        <div className="inspector-section-head">
          <h3>本地上传</h3>
        </div>
        <form className="upload-box" onSubmit={(e) => void handleLocalSampleUpload(e)}>
          <div className="grid grid-cols-2 gap-4">
            <div className="field">
              <label htmlFor="collect-upload-file">选择图片</label>
              <Input
                id="collect-upload-file"
                ref={uploadInputRef}
                type="file"
                accept="image/jpeg,image/png"
                disabled={uploadingSample}
                onChange={(e) => selectUploadFile(e.target.files?.[0] || null)}
              />
            </div>
            <div className="field">
              <label htmlFor="collect-upload-label">目标类别</label>
              <Select value={uploadLabel} onValueChange={(v) => setUploadLabel(v as SampleLabel)}>
                <SelectTrigger id="collect-upload-label">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="complete">完整</SelectItem>
                  <SelectItem value="crossed_out">已划除</SelectItem>
                  <SelectItem value="covered">已遮挡</SelectItem>
                  <SelectItem value="absent">已脱落</SelectItem>
                  <SelectItem value="unknown_challenge">挑战</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>

          {uploadFile && uploadPreviewUrl && (
            <div className="upload-preview-row">
              <img
                src={uploadPreviewUrl}
                alt="预览"
                className="upload-preview-thumb"
                onError={() => {
                  if (previewUrlRef.current) {
                    URL.revokeObjectURL(previewUrlRef.current)
                    previewUrlRef.current = ""
                  }
                  setUploadPreviewUrl("")
                  flash("无法预览所选图片")
                }}
              />
              <div className="upload-preview-info">
                <b>{uploadFile.name}</b>
              </div>
              <button
                type="button"
                className="icon-btn"
                disabled={uploadingSample}
                aria-label="清除图片"
                onClick={() => {
                  selectUploadFile(null)
                  if (uploadInputRef.current) uploadInputRef.current.value = ""
                }}
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
          )}

          <button type="submit" className="btn block" disabled={uploadingSample || !uploadFile}>
            <ImagePlus size={16} aria-hidden="true" />
            {uploadingSample ? "上传中…" : "上传入库"}
          </button>
        </form>
      </section>

      <SampleGalleryCard
        mode={mode}
        datasetSummary={datasetSummary}
        counts={counts}
        autoCapturedCount={autoCapturedCount}
        externalReloadTick={externalReloadTick}
        token={token}
        flash={flash}
        onRefresh={onRefresh}
        onStorageChanged={onStorageChanged}
        onConfirm={onConfirm}
        onRequestClearAllSamples={onRequestClearAllSamples}
      />

      <details className="inspector-group">
        <summary>
          <span>证据补录</span>
          <Upload size={16} aria-hidden="true" />
        </summary>
        <form className="inspector-group-body" onSubmit={(e) => void submitManualEvidence(e)}>
          <div className="field">
            <label htmlFor="evidence-upload-file">证据图片</label>
            <Input
              id="evidence-upload-file"
              ref={evidenceFileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </div>
          <div className="grid grid-cols-2 gap-4">
            <div className="field">
              <label htmlFor="evidence-cycle-id">周期编号</label>
              <Input
                id="evidence-cycle-id"
                list="cycle-options"
                value={cycle}
                onChange={(e) => setCycle(e.target.value)}
                placeholder="自动"
                className="mono"
              />
              <datalist id="cycle-options">
                {cycles.map((c) => (
                  <option key={c.cycle_id} value={c.cycle_id} />
                ))}
              </datalist>
            </div>
            <div className="field">
              <label htmlFor="evidence-kind">证据类型</label>
              <Select value={kind} onValueChange={setKind}>
                <SelectTrigger id="evidence-kind">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="initial_label">初始标签</SelectItem>
                  <SelectItem value="A">划除</SelectItem>
                  <SelectItem value="B">遮挡</SelectItem>
                  <SelectItem value="C">脱落</SelectItem>
                  <SelectItem value="anomaly">异常</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>
          <div className="field">
            <label htmlFor="evidence-label-status">标签状态</label>
            <Select value={label} onValueChange={setLabel}>
              <SelectTrigger id="evidence-label-status">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="complete">完整</SelectItem>
                <SelectItem value="crossed_out">已划除</SelectItem>
                <SelectItem value="covered">已遮挡</SelectItem>
                <SelectItem value="absent">已脱落</SelectItem>
                <SelectItem value="unknown">未知</SelectItem>
              </SelectContent>
            </Select>
          </div>
          <button type="submit" className="btn block" disabled={submitting}>
            <Upload size={16} aria-hidden="true" />
            {submitting ? "上传中…" : "归档证据"}
          </button>
        </form>
      </details>
    </>
  )
}
