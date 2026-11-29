import { LazyMotion, domAnimation } from "motion/react"
import { Toaster } from "sonner"
import { EngineerAuthModal } from "@/components/EngineerAuthModal"
import { EngineerNavRail } from "@/components/EngineerNavRail"
import { OperatorView } from "@/components/OperatorView"
import { ShowcasePage } from "@/components/ShowcasePage"
import { ConfirmModal, SnapshotModal } from "@/components/StationModals"
import { StationStatusbar, StationTopbar } from "@/components/StationTopbar"
import { AuditHubView } from "@/features/audit/AuditHubView"
import { MesRecallOverlay } from "@/features/audit/MesRecallOverlay"
import type { MesStatus } from "@/features/audit/types"
import { LiveStudioWorkspace } from "@/features/monitor/LiveStudioWorkspace"
import { RedRabbitOverlay } from "@/features/red-rabbit/RedRabbitOverlay"
import { SystemSettingsView } from "@/features/settings/SystemSettingsView"
import { AiStudioView } from "@/features/training/AiStudioView"
import { useStationController } from "@/hooks/useStationController"

function App() {
  const c = useStationController()

  if (c.showShowcase) {
    return (
      <div className="showcase-viewport">
        <ShowcasePage
          onEnterStation={() => {
            c.setShowShowcase(false)
            window.history.replaceState(null, "", "/")
          }}
        />
      </div>
    )
  }

  const rrBypassed = Boolean(c.redRabbit?.bypassed_in_debug) && c.rrState !== "CHALLENGE_HARD_LOCK"
  const rrBlocking = !rrBypassed && (c.rrState === "CHALLENGE_REQUIRED" || c.rrState === "CHALLENGE_HARD_LOCK")
  const mesRecallBlocking = Boolean(c.state.mes?.enabled && c.state.mes?.recall_locked)
  const backgroundStreamPaused = rrBlocking || c.rrAuditOpen || mesRecallBlocking

  return (
    <LazyMotion features={domAnimation}>
      <div className={`shell ${c.role === "operator" ? "operator-shell" : "studio-shell"}`}>
      <StationTopbar
        role={c.role}
        connected={c.connected}
        currentTime={c.currentTime}
        theme={c.theme}
        rrState={c.rrState}
        rrBadgeTone={c.rrBadgeTone}
        rrBadgeLabel={c.rrBadgeLabel}
        error={c.error}
        refreshing={c.refreshing}
        state={c.state}
        loginTriggerRef={c.loginTriggerRef}
        onToggleTheme={() => c.setTheme((cur) => (cur === "light" ? "dark" : "light"))}
        onOpenAuthModal={() => c.setAuthModalOpen(true)}
        onOpenRrAudit={() => c.setRrAuditOpen(true)}
        onRefresh={() => {
          void c.refresh(true)
          if (c.activeModule === "audit" && c.auditTab === "storage") {
            void c.loadStorageOverview()
          }
        }}
        onExitEngineer={() => c.lockEngineerSession("已锁定后台，返回普通监看")}
      />

      {c.role === "operator" ? (
        <main className="content content-op">
          <OperatorView
            state={c.state}
            evidence={c.evidence}
            shutterKey={c.captureShutterSeq}
            streamPaused={backgroundStreamPaused}
            onResetAlarm={() => void c.simulateScenario("reset")}
          />
        </main>
      ) : (
        <>
          <div className="studio-body">
            <EngineerNavRail
              activeModule={c.activeModule}
              datasetTotalSamples={Number(c.datasetSummary.total_samples || 0)}
              isTraining={c.isTraining}
              trainingProgressPct={Number(c.trainingStatus.progress_pct || 0)}
              totalCount={c.totalCount}
              engineerEntryFocusRef={c.engineerEntryFocusRef}
              onSelectModule={(next) => c.navigateEngineer(next)}
            />

            <main className="studio-workspace">
              {c.activeModule === "monitor" && (
                <LiveStudioWorkspace
                  mode="monitor"
                  monitorTab={c.monitorTab}
                  onChangeMonitorTab={c.setMonitorTab}
                  state={c.state}
                  config={c.config}
                  evidence={c.evidence}
                  cycles={c.cycles}
                  datasetSummary={c.datasetSummary}
                  token={c.adminToken}
                  simulating={c.simulating}
                  mirrorHorizontal={c.mirrorHorizontal}
                  togglingMirror={c.togglingMirror}
                  shutterKey={c.captureShutterSeq}
                  streamPaused={backgroundStreamPaused}
                  totalCount={c.totalCount}
                  passCount={c.passCount}
                  alarmCount={c.alarmCount}
                  avgTaktTime={c.avgTakt}
                  statsScope={c.statsScope}
                  onSimulate={(scenario) => void c.simulateScenario(scenario)}
                  onSwitchWorkMode={(mode) => void c.switchWorkMode(mode)}
                  onToggleAuxRois={(show) => void c.toggleAuxRois(show)}
                  onToggleMirror={(mirror) => void c.toggleMirrorHorizontal(mirror)}
                  onManualCapture={() => void c.captureLiveFrame()}
                  onRefresh={() => c.refresh(true)}
                  onStorageChanged={c.loadStorageOverview}
                  onConfirm={c.setConfirmDialog}
                  flash={c.flash}
                  onNavigate={c.navigateEngineer}
                />
              )}

              {c.activeModule === "ai_studio" && (
                <AiStudioView
                  activeTab={c.aiTab}
                  onChangeTab={c.setAiTab}
                  state={c.state}
                  config={c.config}
                  evidence={c.evidence}
                  cycles={c.cycles}
                  models={c.models}
                  datasetSummary={c.datasetSummary}
                  trainingStatus={c.trainingStatus}
                  trainingError={c.trainingError}
                  token={c.adminToken}
                  simulating={c.simulating}
                  mirrorHorizontal={c.mirrorHorizontal}
                  togglingMirror={c.togglingMirror}
                  shutterKey={c.captureShutterSeq}
                  streamPaused={backgroundStreamPaused}
                  onSimulate={(scenario) => void c.simulateScenario(scenario)}
                  onSwitchWorkMode={(mode) => void c.switchWorkMode(mode)}
                  onToggleAuxRois={(show) => void c.toggleAuxRois(show)}
                  onToggleMirror={(mirror) => void c.toggleMirrorHorizontal(mirror)}
                  onManualCapture={() => void c.captureLiveFrame()}
                  onRefresh={() => c.refresh(true)}
                  onStorageChanged={c.loadStorageOverview}
                  onConfirm={c.setConfirmDialog}
                  flash={c.flash}
                  onNavigate={c.navigateEngineer}
                />
              )}

              {c.activeModule === "audit" && (
                <AuditHubView
                  activeTab={c.auditTab}
                  onChangeTab={c.setAuditTab}
                  state={c.state}
                  models={c.models}
                  datasetSummary={c.datasetSummary}
                  storageOverview={c.storageOverview}
                  storageLoading={c.storageLoading}
                  storageError={c.storageError}
                  isInventoryAvailable={c.isBusinessInventoryAvailable}
                  cycles={c.cycles}
                  evidence={c.evidence}
                  events={c.displayedEvents}
                  eventsLoading={c.timelineLoading}
                  eventsError={c.timelineError}
                  selectedCycleId={c.displayedCycleId}
                  filmstripItems={c.filmstripItems}
                  activeSnapshot={c.activeSnapshot}
                  passCount={c.passCount}
                  alarmCount={c.alarmCount}
                  totalCount={c.totalCount}
                  token={c.adminToken}
                  flash={c.flash}
                  onConfirm={c.setConfirmDialog}
                  onSelectCycle={(id) => void c.openEvents(id)}
                  onRetryEvents={() => {
                    if (c.displayedCycleId) void c.loadCycleEvents(c.displayedCycleId, { silent: false })
                  }}
                  onClearSelectedCycle={c.clearSelectedCycle}
                  onOpenSnapshot={(item) => {
                    c.setActiveSnapshot(item)
                    void c.openEvents(item.cycleId)
                  }}
                  onManualCapture={() => void c.captureLiveFrame()}
                  onSaved={async () => {
                    await c.refresh(true)
                    await c.loadStorageOverview()
                  }}
                  onRefreshStorage={() => void c.loadStorageOverview()}
                  onNavigate={c.navigateEngineer}
                />
              )}

              {c.activeModule === "settings" && (
                <SystemSettingsView
                  activeCategory={c.settingsCategory}
                  onChangeCategory={c.setSettingsCategory}
                  state={c.state}
                  config={c.config}
                  history={c.history}
                  token={c.adminToken}
                  mirrorHorizontal={c.mirrorHorizontal}
                  togglingMirror={c.togglingMirror}
                  flash={c.flash}
                  onSaved={() => c.refresh(true)}
                  onToggleAuxRois={(show) => void c.toggleAuxRois(show)}
                  onToggleMirror={(mirror) => void c.toggleMirrorHorizontal(mirror)}
                  onSwitchWorkMode={(mode) => void c.switchWorkMode(mode)}
                  onOpenRrAudit={() => c.setRrAuditOpen(true)}
                  onOpenShowcase={() => {
                    c.setShowShowcase(true)
                    window.history.replaceState(null, "", "/?showcase=1")
                  }}
                  onLockSession={() => c.lockEngineerSession("已锁定后台，返回普通监看")}
                  onNavigate={c.navigateEngineer}
                />
              )}
            </main>
          </div>

          <StationStatusbar
            camW={c.camW}
            camH={c.camH}
            state={c.state}
            mirrorHorizontal={c.mirrorHorizontal}
            workMode={c.workMode}
          />
        </>
      )}

      <RedRabbitOverlay
        state={c.state}
        redRabbit={c.redRabbit}
        adminToken={c.adminToken}
        manualOpen={c.rrAuditOpen}
        onCloseManual={() => c.setRrAuditOpen(false)}
        onOpenEngineerAuth={() => c.setAuthModalOpen(true)}
        onUpdated={() => c.refresh(true)}
        flash={c.flash}
      />

      <MesRecallOverlay
        mes={(c.state.mes as MesStatus | undefined) ?? null}
        adminToken={c.adminToken}
        onOpenEngineerAuth={() => c.setAuthModalOpen(true)}
        onUpdated={() => c.refresh(true)}
        flash={c.flash}
      />

      <EngineerAuthModal
        open={c.authModalOpen}
        onClose={() => c.setAuthModalOpen(false)}
        onAuthenticated={c.handleAuthenticated}
        triggerRef={c.loginTriggerRef}
      />

      <SnapshotModal
        item={c.role === "engineer" ? c.activeSnapshot : null}
        onClose={() => c.setActiveSnapshot(null)}
      />

      <ConfirmModal
        dialog={c.role === "engineer" ? c.confirmDialog : null}
        onClose={() => c.setConfirmDialog(null)}
      />

      <Toaster theme={c.theme} position="bottom-right" richColors={false} closeButton />
      </div>
    </LazyMotion>
  )
}

export default App
