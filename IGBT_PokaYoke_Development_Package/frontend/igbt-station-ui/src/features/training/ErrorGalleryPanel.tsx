import { useCallback, useMemo, useState } from "react"
import { useAutoAnimate } from "@formkit/auto-animate/react"
import NumberFlow from "@number-flow/react"
import { AlertTriangle, Sliders } from "lucide-react"
import { api } from "@/api/stationClient"
import { buildSafeConfigPayload, labelText, toFiniteNumber, type Data } from "@/lib/station"
import { sampleClassDefs, type HoldoutPrediction, type SampleLabel } from "@/types/station"

const RELABEL_CLASSES = sampleClassDefs.slice(0, 4)

export function ErrorGalleryPanel({
  config,
  latestRun,
  token,
  flash,
  onSaved,
}: {
  config: Data
  latestRun: Data | null | undefined
  token: string
  flash: (s: string) => void
  onSaved: () => Promise<void>
}) {
  const [onlyErrors, setOnlyErrors] = useState(true)
  const [relabelBusyId, setRelabelBusyId] = useState("")
  const [savingThreshold, setSavingThreshold] = useState(false)
  const [gridRef] = useAutoAnimate<HTMLDivElement>()

  const rawConf = toFiniteNumber(config?.thresholds?.label_min_confidence)
  const currentConf =
    rawConf !== null && rawConf > 0 ? Math.min(0.98, Math.max(0.6, rawConf)) : 0.85
  const [confDraft, setConfDraft] = useState<number | null>(null)
  const confVal = confDraft ?? currentConf

  const allPredictions: HoldoutPrediction[] = useMemo(() => {
    const raw = latestRun?.holdout_predictions
    return Array.isArray(raw) ? (raw as HoldoutPrediction[]) : []
  }, [latestRun])

  const visiblePredictions = useMemo(() => {
    const filtered = onlyErrors ? allPredictions.filter((p) => p.is_error) : allPredictions
    return filtered.length > 0 ? filtered : allPredictions.slice(0, 12)
  }, [allPredictions, onlyErrors])

  const errorCount = useMemo(
    () => allPredictions.filter((p) => p.is_error).length,
    [allPredictions]
  )

  const handleRelabel = useCallback(
    async (sampleId: string, label: SampleLabel) => {
      if (!token) {
        flash("请先解锁工程师权限")
        return
      }
      setRelabelBusyId(sampleId)
      try {
        await api<Data>(
          `/api/dataset/sample/${encodeURIComponent(sampleId)}/relabel`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ label }),
          },
          token
        )
        flash(`已重标样本 ${sampleId} -> ${labelText[label] || label}`)
        await onSaved()
      } catch (err) {
        flash(`重标失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setRelabelBusyId("")
      }
    },
    [token, flash, onSaved]
  )

  const handleApplyThreshold = useCallback(async () => {
    if (!token) {
      flash("请先解锁工程师权限")
      return
    }
    setSavingThreshold(true)
    try {
      const payload = buildSafeConfigPayload(config, {
        thresholds: { label_min_confidence: Number(confVal.toFixed(2)) },
      })
      await api<Data>(
        "/api/config",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        token
      )
      flash(`已保存置信度门限 ${Math.round(confVal * 100)}%`)
      await onSaved()
    } catch (err) {
      flash(`阈值保存失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setSavingThreshold(false)
      setConfDraft(null)
    }
  }, [config, confVal, token, flash, onSaved])

  const tradeoffHint =
    confVal >= 0.88
      ? "严苛防漏检（误放行极低，灰区将送入主动学习复核）"
      : confVal >= 0.78
        ? "产线均衡档（兼顾识别效率与防错闭锁）"
        : "宽松高检出（仅建议桌面验证使用）"

  return (
    <>
      <section className="threshold-slider-card" aria-label="防漏检与误报门限滑块">
        <div className="inspector-section-head">
          <h3>
            <Sliders size={16} aria-hidden="true" style={{ display: "inline", marginRight: 8 }} />
            识别置信度门限（防漏检 / 误报单滑块权衡）
          </h3>
          <span className="tag plain mono">
            <NumberFlow className="num-flow" value={Math.round(confVal * 100)} />%
          </span>
        </div>
        <input
          type="range"
          className="optics-range-input"
          min={0.6}
          max={0.98}
          step={0.01}
          aria-label="识别置信度门限"
          value={confVal}
          onChange={(e) => setConfDraft(Number(e.target.value))}
        />
        <div className="optics-slider-head">
          <span className="sub-cap">{tradeoffHint}</span>
          <button
            type="button"
            className="btn sm"
            disabled={savingThreshold}
            onClick={() => void handleApplyThreshold()}
          >
            应用门限
          </button>
        </div>
      </section>

      <section className="panel" aria-label="验证集错题与难例画廊">
        <header className="panel-head">
          <h2>留出验证错题复盘与一键纠偏</h2>
          <span className="sub mono">
            错判 <NumberFlow className="num-flow" value={errorCount} /> / {allPredictions.length}
          </span>
          <div className="right">
            <button
              type="button"
              className={`btn ghost sm ${onlyErrors ? "btn-active" : ""}`}
              onClick={() => setOnlyErrors((v) => !v)}
            >
              {onlyErrors ? "仅看错判/边界" : "查看全部验证帧"}
            </button>
          </div>
        </header>

        <div className="panel-body">
          {allPredictions.length === 0 ? (
            <div className="empty">尚未生成带验证明细的训练运行，完成一次模型训练后即可逐帧复盘纠偏。</div>
          ) : (
            <div ref={gridRef} className="error-gallery-grid">
              {visiblePredictions.map((pred) => {
                const busy = relabelBusyId === pred.sample_id
                return (
                  <article
                    key={pred.sample_id}
                    className={`error-gallery-card ${pred.is_error ? "is-error" : ""}`}
                  >
                    <img
                      src={pred.image_url}
                      alt={`验证样本 ${pred.sample_id}`}
                      className="error-gallery-thumb"
                    />
                    <div className="optics-slider-head">
                      <span style={{ color: pred.is_error ? "var(--bad)" : "var(--ink)" }}>
                        {pred.is_error && (
                          <AlertTriangle size={14} aria-hidden="true" style={{ display: "inline", marginRight: 4 }} />
                        )}
                        真：{labelText[pred.true_label] || pred.true_label}
                      </span>
                      <span className="mono">
                        <NumberFlow
                          className="num-flow"
                          value={Math.round((toFiniteNumber(pred.confidence) ?? 0) * 100)}
                        />
                        %
                      </span>
                    </div>
                    <div style={{ fontSize: 14, color: "var(--ink-2)" }}>
                      预测：{labelText[pred.pred_label] || pred.pred_label} · 裕度{" "}
                      {Math.round((toFiniteNumber(pred.margin) ?? 0) * 100)}%
                    </div>
                    <div className="relabel-row">
                      {RELABEL_CLASSES.map((cls) => (
                        <button
                          key={cls.id}
                          type="button"
                          className={`btn ghost sm ${pred.true_label === cls.id ? "btn-active" : ""}`}
                          disabled={busy}
                          onClick={() => void handleRelabel(pred.sample_id, cls.id)}
                        >
                          改标 {cls.short}
                        </button>
                      ))}
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </div>
      </section>
    </>
  )
}
