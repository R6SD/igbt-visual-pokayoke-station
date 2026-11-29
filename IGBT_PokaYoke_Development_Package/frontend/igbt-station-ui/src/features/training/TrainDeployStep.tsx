import { useState } from "react"
import { AlertTriangle, Sparkles } from "lucide-react"
import { api } from "@/api/stationClient"
import { ErrorGalleryPanel } from "@/features/training/ErrorGalleryPanel"
import { LabelOodCard } from "@/features/training/LabelOodCard"
import { ModelDeployInspector } from "@/features/training/ModelDeployInspector"
import { labelText, type Data } from "@/lib/station"
import { getClassCounts, isDatasetReady, sampleClassDefs } from "@/types/station"

export function TrainDeployStep({
  state,
  config = {},
  models,
  datasetSummary,
  trainingStatus,
  trainingError,
  token,
  flash,
  onSaved,
  onGoCollect,
}: {
  state: Data
  config?: Data
  models: Data[]
  datasetSummary: Data
  trainingStatus: Data
  trainingError: string
  token: string
  flash: (s: string) => void
  onSaved: () => Promise<void>
  onGoCollect: () => void
}) {
  const [bootstrapping, setBootstrapping] = useState(false)

  const isTraining = trainingStatus.state === "TRAINING" || trainingStatus.state === "EXPORTING_ONNX"
  const latestRun = trainingStatus.latest_run
  const historyList: Data[] = Array.isArray(trainingStatus.history) ? trainingStatus.history : []
  const confusionMatrix = latestRun?.confusion_matrix
  const counts = getClassCounts(datasetSummary)
  const readyToTrain = isDatasetReady(datasetSummary)

  const handleBootstrap = async () => {
    setBootstrapping(true)
    try {
      await api<Data>("/api/dataset/bootstrap", { method: "POST" }, token)
      await onSaved()
      flash("演示训练集已就绪")
    } catch (err) {
      flash(`生成失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setBootstrapping(false)
    }
  }

  return (
    <div className="studio-split">
      <div className="studio-board" aria-label="训练看板">
        <section className="panel">
          <header className="panel-head">
            <h2>训练数据</h2>
            <span className={`tag ${readyToTrain ? "pass" : "warn"}`}>
              {readyToTrain ? "可训练" : "缺样本"}
            </span>
            <div className="right">
              <button
                type="button"
                className="btn ghost sm"
                disabled={bootstrapping || isTraining}
                onClick={() => void handleBootstrap()}
              >
                <Sparkles size={14} aria-hidden="true" />
                {bootstrapping ? "生成中…" : "生成演示集"}
              </button>
              <button type="button" className="btn ghost sm" onClick={onGoCollect}>
                返回采集
              </button>
            </div>
          </header>
          <div className="kpi-grid-2">
            <div className="kpi-tile">
              <b className="mono">{datasetSummary.total_samples || 0}</b>
              <span>总样本数</span>
            </div>
            <div className="kpi-tile">
              <b className="mono">{datasetSummary.independent_tube_groups || 0}</b>
              <span>独立料管组</span>
            </div>
          </div>
          <div className="kpi-row kpi-row-5">
            {sampleClassDefs.map((c) => (
              <div className="readout" key={c.id}>
                <b className="mono">{counts[c.id] || 0}</b>
                <small>{c.short}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <header className="panel-head">
            <h2>训练进度</h2>
            <div className="right">
              <span className={`tag ${isTraining ? "warn" : trainingStatus.state === "FAILED" ? "alarm" : "plain"} mono`}>
                {trainingStatus.progress_pct || 0}%
              </span>
            </div>
          </header>
          <div className="panel-body">
            {trainingError && (
              <div className="auth-error" role="alert">
                <AlertTriangle size={16} aria-hidden="true" />
                <span>{trainingError}</span>
              </div>
            )}
            <div className="flex items-center justify-between gap-4">
              <b style={{ fontSize: 16, fontWeight: 600 }}>{trainingStatus.message || "待启动"}</b>
              <span className="mono" style={{ fontSize: 14, color: "var(--ink-2)" }}>
                {trainingStatus.state || "IDLE"}
              </span>
            </div>
            <div className="meter">
              <i
                className={trainingStatus.state === "FAILED" ? "bad" : ""}
                style={{ width: `${Math.min(100, Number(trainingStatus.progress_pct || 0))}%` }}
              />
            </div>

            {historyList.length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table className="grid-table">
                  <thead>
                    <tr>
                      <th>轮次</th>
                      <th>训练损失</th>
                      <th>验证准确率</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyList.map((h) => (
                      <tr key={h.epoch}>
                        <td className="mono">#{h.epoch}</td>
                        <td className="mono">{Number(h.train_loss).toFixed(4)}</td>
                        <td className="mono">{(Number(h.val_accuracy) * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <header className="panel-head">
            <h2>评估报告</h2>
            {latestRun && <span className="tag pass mono">{latestRun.model_version}</span>}
          </header>
          <div className="panel-body">
            {latestRun ? (
              <>
                <div className="kpi-grid-2">
                  <div className="kpi-tile">
                    <b className="mono" style={{ color: "var(--ok)" }}>
                      {latestRun.test_accuracy != null ? `${(Number(latestRun.test_accuracy) * 100).toFixed(1)}%` : "—"}
                    </b>
                    <span>测试准确率</span>
                  </div>
                  <div className="kpi-tile">
                    <b className="mono">
                      {latestRun.val_accuracy != null
                        ? `${(Number(latestRun.val_accuracy) * 100).toFixed(1)}%`
                        : `${latestRun.complete_false_accept_total ?? 0}`}
                    </b>
                    <span>{latestRun.val_accuracy != null ? "验证准确率" : "误放行次数"}</span>
                  </div>
                </div>

                {confusionMatrix && Array.isArray(confusionMatrix.labels) && Array.isArray(confusionMatrix.matrix) && (
                  <div style={{ overflowX: "auto" }}>
                    <table className="grid-table">
                      <thead>
                        <tr>
                          <th>真实 \ 预测</th>
                          {confusionMatrix.labels.map((col: string) => (
                            <th key={col}>{labelText[col] || col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {confusionMatrix.matrix.map((rowVals: number[], rIdx: number) => (
                          <tr key={confusionMatrix.labels[rIdx]}>
                            <td style={{ fontWeight: 600 }}>
                              {labelText[confusionMatrix.labels[rIdx]] || confusionMatrix.labels[rIdx]}
                            </td>
                            {rowVals.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className="mono"
                                style={{
                                  fontWeight: rIdx === cIdx ? 600 : 400,
                                  color: rIdx === cIdx ? "var(--ok)" : val > 0 ? "var(--bad)" : "var(--ink-3)",
                                }}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : (
              <div className="empty">暂无评估报告</div>
            )}
          </div>
        </section>

        <LabelOodCard state={state} token={token} flash={flash} onUpdated={onSaved} />
        <ErrorGalleryPanel
          config={config}
          latestRun={latestRun}
          token={token}
          flash={flash}
          onSaved={onSaved}
        />
      </div>

      <ModelDeployInspector
        state={state}
        models={models}
        trainingStatus={trainingStatus}
        isTraining={isTraining}
        readyToTrain={readyToTrain}
        token={token}
        flash={flash}
        onSaved={onSaved}
      />
    </div>
  )
}
