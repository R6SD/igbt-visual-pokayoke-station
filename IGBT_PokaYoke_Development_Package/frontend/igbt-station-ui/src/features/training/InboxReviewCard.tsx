import { useCallback, useEffect, useState } from "react"
import { useAutoAnimate } from "@formkit/auto-animate/react"
import NumberFlow from "@number-flow/react"
import { Camera, RefreshCw, Trash2 } from "lucide-react"
import { api } from "@/api/stationClient"
import { Input } from "@/components/ui/input"
import { labelText, reasonOf } from "@/lib/station"
import { isEditableTarget, sampleClassDefs, type InboxItem, type SampleLabel } from "@/types/station"

const QUICK_LABELS = sampleClassDefs.slice(0, 4)

export function InboxReviewCard({
  token,
  flash,
  onDatasetChanged,
  onCountChange,
}: {
  token: string
  flash: (s: string) => void
  onDatasetChanged: () => Promise<void>
  onCountChange?: (total: number) => void
}) {
  const [items, setItems] = useState<InboxItem[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [busyId, setBusyId] = useState("")
  const [tubeId, setTubeId] = useState("")
  const [gridRef] = useAutoAnimate<HTMLDivElement>()

  const loadInbox = useCallback(async () => {
    setLoading(true)
    try {
      const res = await api<{ total: number; items: InboxItem[] }>("/api/dataset/inbox?limit=80")
      const nextItems = Array.isArray(res.items) ? res.items : []
      const nextTotal = Number(res.total ?? nextItems.length)
      setItems(nextItems)
      setTotal(nextTotal)
      onCountChange?.(nextTotal)
    } catch (err) {
      flash(`加载待审队列失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setLoading(false)
    }
  }, [flash, onCountChange])

  useEffect(() => {
    let alive = true
    void api<{ total: number; items: InboxItem[] }>("/api/dataset/inbox?limit=80")
      .then((res) => {
        if (!alive) return
        const nextItems = Array.isArray(res.items) ? res.items : []
        const nextTotal = Number(res.total ?? nextItems.length)
        setItems(nextItems)
        setTotal(nextTotal)
        onCountChange?.(nextTotal)
      })
      .catch((err) => {
        if (alive) {
          flash(`加载待审队列失败：${err instanceof Error ? err.message : err}`)
        }
      })
    return () => {
      alive = false
    }
  }, [flash, onCountChange])

  const handleCaptureToInbox = useCallback(async () => {
    if (!token) {
      flash("请先解锁工程师权限")
      return
    }
    setBusyId("__capture__")
    try {
      await api<InboxItem>(
        "/api/dataset/inbox/capture",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reason: "MANUAL_INBOX_FLAG" }),
        },
        token
      )
      flash("已送入主动学习难例待审队列")
      await loadInbox()
    } catch (err) {
      flash(`送入待审失败：${err instanceof Error ? err.message : err}`)
    } finally {
      setBusyId("")
    }
  }, [token, flash, loadInbox])

  const handleApprove = useCallback(
    async (item: InboxItem, label: SampleLabel) => {
      if (!token) {
        flash("请先解锁工程师权限")
        return
      }
      setBusyId(item.item_id)
      try {
        const res = await api<{ remaining: number }>(
          `/api/dataset/inbox/${encodeURIComponent(item.item_id)}/approve`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              label,
              pipe_color: item.pipe_color === "blue" ? "blue" : "yellow",
              physical_tube_id: tubeId.trim() || undefined,
            }),
          },
          token
        )
        flash(`已批准入库：${labelText[label] || label}`)
        setItems((prev) => prev.filter((x) => x.item_id !== item.item_id))
        const rem = Number(res.remaining ?? Math.max(0, total - 1))
        setTotal(rem)
        onCountChange?.(rem)
        await onDatasetChanged()
      } catch (err) {
        flash(`批准入库失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setBusyId("")
      }
    },
    [token, tubeId, total, flash, onDatasetChanged, onCountChange]
  )

  const handleDismiss = useCallback(
    async (item: InboxItem) => {
      if (!token) {
        flash("请先解锁工程师权限")
        return
      }
      setBusyId(item.item_id)
      try {
        const res = await api<{ remaining: number }>(
          `/api/dataset/inbox/${encodeURIComponent(item.item_id)}`,
          { method: "DELETE" },
          token
        )
        flash("已丢弃该待审帧")
        setItems((prev) => prev.filter((x) => x.item_id !== item.item_id))
        const rem = Number(res.remaining ?? Math.max(0, total - 1))
        setTotal(rem)
        onCountChange?.(rem)
      } catch (err) {
        flash(`移除失败：${err instanceof Error ? err.message : err}`)
      } finally {
        setBusyId("")
      }
    },
    [token, total, flash, onCountChange]
  )

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return
      if (isEditableTarget(e.target)) return
      if (document.querySelector('[role="dialog"], [role="alertdialog"]')) return
      if (e.key < "1" || e.key > "4") return
      const topItem = items[0]
      if (!topItem || busyId === topItem.item_id) return
      const cls = QUICK_LABELS[Number(e.key) - 1]
      if (!cls) return
      e.preventDefault()
      void handleApprove(topItem, cls.id)
    }
    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [items, busyId, handleApprove])

  return (
    <div className="studio-board" aria-label="主动学习难例待审工作台">
      <section className="panel">
        <header className="panel-head">
          <h2>主动学习待审收件箱（灰区 35%–72% 与 OOD 自动入队）</h2>
          <span className="sub mono">
            待审 <NumberFlow className="num-flow" value={total} /> 条
          </span>
          <div className="right">
            <Input
              placeholder="可选绑定料管批号 (如 TUBE_09)"
              aria-label="绑定料管号"
              value={tubeId}
              onChange={(e) => setTubeId(e.target.value)}
              style={{ width: 220 }}
            />
            <button
              type="button"
              className="btn sm"
              disabled={busyId === "__capture__"}
              onClick={() => void handleCaptureToInbox()}
            >
              <Camera size={16} aria-hidden="true" />
              将当前画面送入待审
            </button>
            <button
              type="button"
              className={`icon-btn ${loading ? "busy" : ""}`}
              aria-label="刷新待审队列"
              onClick={() => void loadInbox()}
            >
              <RefreshCw size={16} aria-hidden="true" />
            </button>
          </div>
        </header>

        <div className="panel-body">
          {items.length === 0 ? (
            <div className="empty">
              暂无待复核难例。产线出现低置信度灰区或 OOD 拒识时将自动节流抓拍至此，也可点击右上角手动送审。
            </div>
          ) : (
            <div ref={gridRef} className="inbox-grid">
              {items.map((item) => {
                const disabled = busyId === item.item_id
                return (
                  <article key={item.item_id} className="inbox-card">
                    <img
                      src={item.image_url}
                      alt={`待审样本 ${item.item_id}`}
                      className="inbox-thumb"
                    />
                    <div className="optics-slider-head">
                      <span>预测：{labelText[item.predicted_label] || item.predicted_label}</span>
                      <span className="mono">
                        <NumberFlow className="num-flow" value={Math.round(item.confidence * 100)} />%
                      </span>
                    </div>
                    <div style={{ fontSize: 14, color: "var(--ink-2)" }}>
                      {reasonOf(item.reason) || item.reason}
                    </div>
                    <div className="inbox-actions">
                      {QUICK_LABELS.map((cls, idx) => (
                        <button
                          key={cls.id}
                          type="button"
                          className="btn ghost sm"
                          disabled={disabled}
                          onClick={() => void handleApprove(item, cls.id)}
                        >
                          <span className="hotkey-cap">{idx + 1}</span>
                          {cls.short}
                        </button>
                      ))}
                      <button
                        type="button"
                        className="btn ghost sm btn-outline-bad"
                        disabled={disabled}
                        aria-label={`丢弃 ${item.item_id}`}
                        onClick={() => void handleDismiss(item)}
                      >
                        <Trash2 size={14} aria-hidden="true" />
                        丢弃
                      </button>
                    </div>
                  </article>
                )
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
