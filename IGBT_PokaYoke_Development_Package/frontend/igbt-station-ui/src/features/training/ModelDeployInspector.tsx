import { useRef, useState } from "react"
import { AlertTriangle, Copy, Play, Upload } from "lucide-react"
import { api } from "@/api/stationClient"
import { Input } from "@/components/ui/input"
import { dateTimeOf, type Data } from "@/lib/station"

export function ModelDeployInspector({
  state,
  models,
  trainingStatus,
  isTraining,
  readyToTrain,
  token,
  flash,
  onSaved,
}: {
  state: Data
  models: Data[]
  trainingStatus: Data
  isTraining: boolean
  readyToTrain: boolean
  token: string
  flash: (s: string) => void
  onSaved: () => Promise<void>
}) {
  const [epochs, setEpochs] = useState("12")
  const [inputSize, setInputSize] = useState("96")
  const [batchSize, setBatchSize] = useState("8")
  const [lr, setLr] = useState("0.0025")
  const [resumeFromLatest, setResumeFromLatest] = useState(false)
  const [useAugmentation, setUseAugmentation] = useState(true)
  const [trainFormError, setTrainFormError] = useState("")
  const [starting, setStarting] = useState(false)

  const [onnxFile, setOnnxFile] = useState<File | null>(null)
  const onnxInputRef = useRef<HTMLInputElement | null>(null)
  const [onnxInputHeight, setOnnxInputHeight] = useState("")
  const [importingOnnx, setImportingOnnx] = useState(false)

  const [name, setName] = useState("opencv-mlp-cpp-igbt")
  const [version, setVersion] = useState("v1.0.0")
  const [sha, setSha] = useState("")
  const [notes, setNotes] = useState("")
  const [registering, setRegistering] = useState(false)

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault()
    const epochsVal = Number(epochs)
    if (!epochs.trim() || !Number.isInteger(epochsVal) || epochsVal < 2 || epochsVal > 50) {
      const msg = "训练轮数须为 2 ~ 50 整数"
      setTrainFormError(msg)
      flash(msg)
      return
    }
    const inputSizeVal = Number(inputSize)
    if (!inputSize.trim() || !Number.isInteger(inputSizeVal) || inputSizeVal < 64 || inputSizeVal > 320) {
      const msg = "输入尺寸须为 64 ~ 320 整数"
      setTrainFormError(msg)
      flash(msg)
      return
    }
    const batchSizeVal = Number(batchSize)
    if (!batchSize.trim() || !Number.isInteger(batchSizeVal) || batchSizeVal < 2 || batchSizeVal > 64) {
      const msg = "批次大小须为 2 ~ 64 整数"
      setTrainFormError(msg)
      flash(msg)
      return
    }
    const lrVal = Number(lr)
    if (!lr.trim() || !Number.isFinite(lrVal) || lrVal <= 0 || lrVal > 0.1) {
      const msg = "学习率须在 (0, 0.1] 之间"
      setTrainFormError(msg)
      flash(msg)
      return
    }
    setTrainFormError("")
    setStarting(true)
    try {
      await api<Data>(
        "/api/training/start",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            epochs: epochsVal,
            input_size: inputSizeVal,
            batch_size: batchSizeVal,
            learning_rate: lrVal,
            resume_from_latest: resumeFromLatest,
            use_augmentation: useAugmentation,
          }),
        },
        token
      )
      flash("已启动训练任务")
      await onSaved()
    } catch (err) {
      flash(`启动失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setStarting(false)
    }
  }

  const handleImportOnnx = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!onnxFile) return flash("请选择 ONNX 文件")
    const safeVersion = onnxFile.name
      .replace(/\.onnx$/i, "")
      .replace(/[^A-Za-z0-9._-]/g, "_")
      .replace(/^[_.-]+|[_.-]+$/g, "")
      .slice(0, 60)
    const headers: Record<string, string> = {
      "Content-Type": "application/octet-stream",
      "X-Input-Size": String(Math.max(32, Math.min(1024, Math.round(Number(inputSize) || 96)))),
    }
    const parsedHeight = Number(onnxInputHeight)
    if (onnxInputHeight.trim() && Number.isInteger(parsedHeight) && parsedHeight >= 32 && parsedHeight <= 1024) {
      headers["X-Input-Height"] = String(parsedHeight)
    }
    if (safeVersion) {
      headers["X-Model-Version"] = safeVersion
    }
    setImportingOnnx(true)
    try {
      const res = await api<Data>(
        "/api/models/import_onnx",
        {
          method: "POST",
          headers,
          body: onnxFile,
        },
        token
      )
      setOnnxFile(null)
      if (onnxInputRef.current) onnxInputRef.current.value = ""
      flash(`已导入并加载 ${res.model_version || "ONNX 模型"}`)
      await onSaved()
    } catch (err) {
      flash(`导入失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setImportingOnnx(false)
    }
  }

  const handleActivateModel = async (modelId: string, modelVer: string) => {
    try {
      await api<Data>(`/api/models/${encodeURIComponent(modelId)}/activate`, { method: "POST" }, token)
      flash(`已启用 ${modelVer}`)
      await onSaved()
    } catch (err) {
      flash(`切换失败：${err instanceof Error ? err.message : err}`)
    }
  }

  const registerManual = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!token) return flash("请重新登录")
    setRegistering(true)
    try {
      await api(
        "/api/models",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_name: name,
            model_version: version,
            sha256: sha.toLowerCase(),
            license_status: "reviewed",
            notes,
          }),
        },
        token
      )
      flash("模型已登记")
      setSha("")
      await onSaved()
    } catch (err) {
      flash(`登记失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setRegistering(false)
    }
  }

  const copyHash = (hash: string) => {
    navigator.clipboard
      .writeText(hash)
      .then(() => flash("已复制 SHA256"))
      .catch(() => flash("复制失败"))
  }

  return (
    <aside className="studio-inspector" aria-label="超参与模型库">
      <div className="studio-inspector-scroll-wrap">
        <div className="studio-inspector-body">
          <section className="inspector-section">
            <div className="inspector-section-head">
              <h3>训练参数</h3>
              <span className="tag pass mono" style={{ maxWidth: 180, overflow: "hidden", textOverflow: "ellipsis" }}>
                {state.model_version || "C++20"}
              </span>
            </div>

            <form className="grid gap-4" onSubmit={(e) => void handleStartTraining(e)} noValidate>
              <div className="grid grid-cols-2 gap-4">
                <div className="field">
                  <label htmlFor="train-epochs">训练轮数</label>
                  <Input
                    id="train-epochs"
                    type="number"
                    min="2"
                    max="50"
                    step="1"
                    value={epochs}
                    placeholder="2-50"
                    onChange={(e) => {
                      setEpochs(e.target.value)
                      if (trainFormError) setTrainFormError("")
                    }}
                    className="mono"
                  />
                </div>
                <div className="field">
                  <label htmlFor="train-input-size">输入尺寸</label>
                  <Input
                    id="train-input-size"
                    type="number"
                    min="64"
                    max="320"
                    step="1"
                    value={inputSize}
                    placeholder="64-320"
                    onChange={(e) => {
                      setInputSize(e.target.value)
                      if (trainFormError) setTrainFormError("")
                    }}
                    className="mono"
                  />
                </div>
                <div className="field">
                  <label htmlFor="train-batch-size">批次大小</label>
                  <Input
                    id="train-batch-size"
                    type="number"
                    min="2"
                    max="64"
                    step="1"
                    value={batchSize}
                    placeholder="2-64"
                    onChange={(e) => {
                      setBatchSize(e.target.value)
                      if (trainFormError) setTrainFormError("")
                    }}
                    className="mono"
                  />
                </div>
                <div className="field">
                  <label htmlFor="train-lr">学习率</label>
                  <Input
                    id="train-lr"
                    type="number"
                    min="0.0001"
                    max="0.1"
                    step="0.0005"
                    value={lr}
                    placeholder="默认"
                    onChange={(e) => {
                      setLr(e.target.value)
                      if (trainFormError) setTrainFormError("")
                    }}
                    className="mono"
                  />
                </div>
              </div>

              <div className="grid gap-3">
                <label className="check">
                  <input
                    type="checkbox"
                    checked={resumeFromLatest}
                    onChange={(e) => setResumeFromLatest(e.target.checked)}
                  />
                  增量微调
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={useAugmentation}
                    onChange={(e) => setUseAugmentation(e.target.checked)}
                  />
                  光学增强
                </label>
              </div>

              {trainFormError && (
                <div className="auth-error" role="alert">
                  <AlertTriangle size={16} aria-hidden="true" />
                  <span>{trainFormError}</span>
                </div>
              )}

              <button
                type="submit"
                className="btn block"
                disabled={isTraining || starting || !readyToTrain}
              >
                <Play size={16} aria-hidden="true" />
                {isTraining ? `训练中 ${trainingStatus.progress_pct || 0}%` : "开始训练"}
              </button>
            </form>
          </section>

          <section className="inspector-section">
            <div className="inspector-section-head">
              <h3>模型版本</h3>
              <span className="mono" style={{ fontSize: 14, color: "var(--ink-2)" }}>
                {models.length}
              </span>
            </div>
            {models.length ? (
              <div className="model-list">
                {models.map((m) => {
                  const isActive = state.model_version === m.model_version
                  const tip = `${m.model_name} · ${m.sha256 || ""} · ${dateTimeOf(m.created_at_utc)}`
                  return (
                    <div className="model-row" key={m.model_id} title={tip}>
                      <div className="name mono">{m.model_version}</div>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => copyHash(String(m.sha256 || ""))}
                          title="复制 SHA256"
                          aria-label={`复制 ${m.model_version} 哈希`}
                        >
                          <Copy size={14} aria-hidden="true" />
                        </button>
                        {isActive ? (
                          <span className="tag pass">运行中</span>
                        ) : (
                          <button
                            type="button"
                            className="btn ghost sm"
                            onClick={() => void handleActivateModel(m.model_id, m.model_version)}
                          >
                            启用
                          </button>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            ) : (
              <div className="empty">暂无模型</div>
            )}
          </section>

          <details className="inspector-group">
            <summary>
              <span>导入 ONNX 权重</span>
            </summary>
            <form className="inspector-group-body" onSubmit={(e) => void handleImportOnnx(e)}>
              <div className="field">
                <label htmlFor="onnx-import-file">权重文件</label>
                <Input
                  id="onnx-import-file"
                  ref={onnxInputRef}
                  type="file"
                  accept=".onnx,application/octet-stream"
                  onChange={(e) => setOnnxFile(e.target.files?.[0] || null)}
                />
              </div>
              <div className="field">
                <label htmlFor="onnx-import-height">可选输入高度（留空同宽，如 64）</label>
                <Input
                  id="onnx-import-height"
                  type="number"
                  min="32"
                  max="1024"
                  step="1"
                  value={onnxInputHeight}
                  placeholder="默认同输入尺寸"
                  onChange={(e) => setOnnxInputHeight(e.target.value)}
                  className="mono"
                />
              </div>
              <button type="submit" className="btn block" disabled={importingOnnx || !onnxFile}>
                <Upload size={16} aria-hidden="true" />
                {importingOnnx ? "导入中…" : "导入并启用"}
              </button>
            </form>
          </details>

          <details className="inspector-group">
            <summary>
              <span>手动登记哈希</span>
            </summary>
            <form className="inspector-group-body" onSubmit={(e) => void registerManual(e)}>
              <div className="grid grid-cols-2 gap-4">
                <div className="field">
                  <label htmlFor="model-reg-name">模型名称</label>
                  <Input
                    id="model-reg-name"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    required
                    placeholder="名称"
                    className="mono"
                  />
                </div>
                <div className="field">
                  <label htmlFor="model-reg-version">版本号</label>
                  <Input
                    id="model-reg-version"
                    value={version}
                    onChange={(e) => setVersion(e.target.value)}
                    required
                    placeholder="如v1"
                    className="mono"
                  />
                </div>
              </div>
              <div className="field">
                <label htmlFor="model-reg-sha256">校验哈希</label>
                <Input
                  id="model-reg-sha256"
                  className="mono"
                  value={sha}
                  onChange={(e) => setSha(e.target.value)}
                  required
                  pattern="[0-9a-fA-F]{64}"
                  maxLength={64}
                  placeholder="哈希"
                />
              </div>
              <div className="field">
                <label htmlFor="model-reg-notes">备注说明</label>
                <Input
                  id="model-reg-notes"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="选填"
                />
              </div>
              <button type="submit" className="btn block" disabled={registering}>
                {registering ? "登记中…" : "确认登记"}
              </button>
            </form>
          </details>
        </div>
      </div>
    </aside>
  )
}
