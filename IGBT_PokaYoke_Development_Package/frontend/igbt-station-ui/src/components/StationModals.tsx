import { useEffect, useRef, useState } from "react"
import { AlertDialog, Dialog } from "radix-ui"
import { Download, ShieldAlert, X } from "lucide-react"
import { CameraFrame } from "@/components/CameraFrame"
import type { FilmstripItem } from "@/components/Filmstrip"
import { dateTimeOf, labelText, pipeText, reasonOf, verdictOf } from "@/lib/station"
import type { ConfirmDialogState } from "@/types/station"

function ConfirmModalContent({
  dialog,
  busyRef,
  onClose,
}: {
  dialog: ConfirmDialogState
  busyRef: React.MutableRefObject<boolean>
  onClose: () => void
}) {
  const [acknowledged, setAcknowledged] = useState(false)
  const [busy, setBusy] = useState(false)
  const cancelBtnRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    busyRef.current = busy
    return () => {
      busyRef.current = false
    }
  }, [busy, busyRef])

  const canConfirm = !busy && (!dialog.requireCheckLabel || acknowledged)

  const handleConfirm = async () => {
    if (!canConfirm) return
    busyRef.current = true
    setBusy(true)
    try {
      await dialog.onConfirm()
      busyRef.current = false
      onClose()
    } finally {
      busyRef.current = false
      setBusy(false)
    }
  }

  return (
    <AlertDialog.Portal>
      <AlertDialog.Overlay
        className="modal-scrim"
        onClick={() => {
          if (!busy) onClose()
        }}
      />
      <AlertDialog.Content
        className="modal confirm-modal"
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          cancelBtnRef.current?.focus()
        }}
        onEscapeKeyDown={(e) => {
          if (busy) e.preventDefault()
        }}
      >
        <header className="panel-head">
          <AlertDialog.Title asChild>
            <h2 id="confirm-dialog-title" className="flex items-center gap-2">
              <ShieldAlert
                size={18}
                aria-hidden="true"
                style={{ color: dialog.tone === "danger" ? "var(--bad)" : "var(--warn)" }}
              />
              {dialog.title}
            </h2>
          </AlertDialog.Title>
          <div className="right">
            <button
              type="button"
              className="icon-btn"
              disabled={busy}
              onClick={onClose}
              aria-label="关闭"
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        </header>
        <div className="panel-body">
          <div className={`confirm-consequence ${dialog.tone === "danger" ? "danger" : ""}`}>
            <AlertDialog.Description asChild>
              <div id="confirm-dialog-desc">{dialog.description}</div>
            </AlertDialog.Description>
            {dialog.consequences && dialog.consequences.length > 0 && (
              <ul>
                {dialog.consequences.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            )}
          </div>

          {dialog.requireCheckLabel && (
            <label className="check" style={{ fontWeight: 600 }}>
              <input
                type="checkbox"
                checked={acknowledged}
                disabled={busy}
                onChange={(e) => setAcknowledged(e.target.checked)}
              />
              <span>{dialog.requireCheckLabel}</span>
            </label>
          )}

          <div className="auth-actions">
            <button
              ref={cancelBtnRef}
              type="button"
              className="btn ghost"
              disabled={busy}
              onClick={onClose}
            >
              取消
            </button>
            <button
              type="button"
              className={`btn ${dialog.tone === "danger" ? "btn-danger" : ""}`}
              disabled={!canConfirm}
              onClick={() => void handleConfirm()}
            >
              {busy ? "执行中…" : dialog.confirmLabel}
            </button>
          </div>
        </div>
      </AlertDialog.Content>
    </AlertDialog.Portal>
  )
}

export function ConfirmModal({ dialog, onClose }: { dialog: ConfirmDialogState | null; onClose: () => void }) {
  const busyRef = useRef(false)
  return (
    <AlertDialog.Root
      open={Boolean(dialog)}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !busyRef.current) onClose()
      }}
    >
      {dialog && (
        <ConfirmModalContent
          key={`${dialog.title}:${dialog.description}`}
          dialog={dialog}
          busyRef={busyRef}
          onClose={onClose}
        />
      )}
    </AlertDialog.Root>
  )
}

function SnapshotModalBody({ item, onClose }: { item: FilmstripItem; onClose: () => void }) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null)
  const v = verdictOf(item.outcome)
  const [mediaMode, setMediaMode] = useState<"image" | "video">(
    item.videoUrl && !item.url ? "video" : "image"
  )
  const isMkv =
    item.videoContainer === "mkv" ||
    item.videoMimeType === "video/x-matroska" ||
    Boolean(item.videoUrl && /\.mkv(?:[?#]|$)/i.test(item.videoUrl))
  const videoExt = isMkv ? "mkv" : "mp4"

  return (
    <Dialog.Portal>
      <Dialog.Overlay className="modal-scrim" />
      <Dialog.Content
        className="modal"
        onOpenAutoFocus={(e) => {
          e.preventDefault()
          closeBtnRef.current?.focus()
        }}
      >
        <header className="panel-head">
          <Dialog.Title asChild>
            <h2 id="snapshot-title">周期详情</h2>
          </Dialog.Title>
          <span className="sub mono">{item.cycleId}</span>
          <div className="right">
            <button ref={closeBtnRef} type="button" className="icon-btn" onClick={onClose} aria-label="关闭">
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        </header>
        <Dialog.Description className="sr-only">
          周期 {item.cycleId} 快照详情
        </Dialog.Description>
        <div className="panel-body">
          {item.videoUrl && (
            <div className="evidence-media-bar">
              <div className="evidence-chips" role="group" aria-label="取证媒体切换">
                {item.url && (
                  <button
                    type="button"
                    aria-pressed={mediaMode === "image"}
                    className={`sim-btn ${mediaMode === "image" ? "busy" : ""}`}
                    onClick={() => setMediaMode("image")}
                  >
                    现场截图
                  </button>
                )}
                <button
                  type="button"
                  aria-pressed={mediaMode === "video"}
                  className={`sim-btn ${mediaMode === "video" ? "busy" : ""}`}
                  onClick={() => setMediaMode("video")}
                >
                  无声取证视频
                </button>
              </div>
              <a
                href={item.videoUrl}
                download={`${item.cycleId}.${videoExt}`}
                className="btn ghost sm"
              >
                <Download size={14} aria-hidden="true" />
                下载视频
              </a>
            </div>
          )}

          {mediaMode === "video" && item.videoUrl ? (
            <video
              key={item.videoUrl}
              className="evidence-video-player"
              src={item.videoUrl}
              controls
              playsInline
              muted
              preload="metadata"
            />
          ) : (
            <CameraFrame
              src={item.url}
              alt="周期证据快照"
              emptyTitle="无快照图像"
              errorTitle="快照不可用"
            />
          )}

          <dl className="dl">
            <dt>判定结果</dt>
            <dd>
              <span className={`tag ${v.tone}`}>{v.word}</span>
            </dd>
            <dt>判定原因</dt>
            <dd>{reasonOf(item.reason) || "—"}</dd>
            <dt>记录时间</dt>
            <dd className="mono">{dateTimeOf(item.timestamp)}</dd>
            <dt>料管颜色</dt>
            <dd>{pipeText(item.pipeColor)}</dd>
            <dt>初始标签</dt>
            <dd>{labelText[item.labelStatus ?? ""] || "—"}</dd>
            {item.videoUrl && (
              <>
                <dt>取证视频</dt>
                <dd className="mono">
                  {item.videoCodec || "MP4"} · {item.videoFps ?? 5} FPS · 无声音轨 (-an)
                  {item.videoSizeBytes ? ` · ${(item.videoSizeBytes / 1024).toFixed(1)} KB` : ""}
                </dd>
              </>
            )}
          </dl>
        </div>
      </Dialog.Content>
    </Dialog.Portal>
  )
}

export function SnapshotModal({ item, onClose }: { item: FilmstripItem | null; onClose: () => void }) {
  return (
    <Dialog.Root
      open={Boolean(item)}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose()
      }}
    >
      {item && (
        <SnapshotModalBody
          key={`${item.cycleId}:${item.videoUrl || ""}:${item.url || ""}`}
          item={item}
          onClose={onClose}
        />
      )}
    </Dialog.Root>
  )
}

export function OutcomeTag({ value }: { value: string }) {
  const v = verdictOf(value)
  return <span className={`tag ${v.tone}`}>{v.word}</span>
}
