import type { RefObject } from "react"
import { m } from "motion/react"
import { engineerModules, type EngineerModule } from "@/types/station"

export function EngineerNavRail({
  activeModule,
  datasetTotalSamples,
  isTraining,
  trainingProgressPct,
  totalCount,
  engineerEntryFocusRef,
  onSelectModule,
}: {
  activeModule: EngineerModule
  datasetTotalSamples: number
  isTraining: boolean
  trainingProgressPct: number
  totalCount: number
  engineerEntryFocusRef: RefObject<HTMLButtonElement | null>
  onSelectModule: (next: EngineerModule) => void
}) {
  return (
    <nav className="studio-rail" aria-label="工程师主导航">
      {engineerModules.map((item) => {
        const Icon = item.icon
        const active = activeModule === item.id
        const badge =
          item.id === "ai_studio"
            ? isTraining
              ? `${trainingProgressPct}%`
              : datasetTotalSamples > 0
                ? `${datasetTotalSamples}`
                : null
            : item.id === "audit" && totalCount > 0
              ? `${totalCount}`
              : null

        return (
          <button
            key={item.id}
            ref={item.id === "monitor" ? engineerEntryFocusRef : undefined}
            type="button"
            title={item.title}
            aria-label={item.title}
            aria-current={active ? "page" : undefined}
            className={`studio-rail-btn ${active ? "on" : ""}`}
            onClick={() => onSelectModule(item.id)}
          >
            {active && (
              <m.span
                layoutId="engineer-nav-active-pill"
                className="studio-rail-active-pill"
                transition={{ type: "spring", stiffness: 420, damping: 34 }}
                aria-hidden="true"
              />
            )}
            <Icon size={18} aria-hidden="true" />
            <span className="studio-rail-label">{item.label}</span>
            {badge !== null && <span className="studio-rail-badge mono">{badge}</span>}
          </button>
        )
      })}
    </nav>
  )
}
