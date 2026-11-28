import { X } from "lucide-react"
import { EngineerAuthModal } from "@/components/EngineerAuthModal"
import { OperatorView } from "@/components/OperatorView"
import { ShowcasePage } from "@/components/ShowcasePage"
import { ConfirmModal, SnapshotModal } from "@/components/StationModals"
import {
  StationStatusBanners,
  StationStatusbar,
  StationTopbar,
} from "@/components/StationTopbar"
import { MesRecallOverlay } from "@/features/audit/MesRecallOverlay"
import { RecordsSettingsStep } from "@/features/audit/RecordsSettingsStep"
import type { MesStatus } from "@/features/audit/types"
import { LiveStudioWorkspace } from "@/features/monitor/LiveStudioWorkspace"
import { RedRabbitOverlay } from "@/features/red-rabbit/RedRabbitOverlay"
import { TrainDeployStep } from "@/features/training/TrainDeployStep"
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

  return (
    <div className={`shell ${c.role === "operator" ? "operator-shell" : "studio-shell"}`}>
      <StationTopbar
        role={c.role}
        connected={c.connected}
        currentTime={c.currentTime}
        theme={c.theme}
        rrState={c.rrState}
        rrBadgeTone={c.rrBadgeTone}
        rrBadgeLabel={c.rrBadgeLabel}
        step={c.step}
        datasetTotalSamples={Number(c.datasetSummary.total_samples || 0)}
        isTraining={c.isTraining}
        trainingProgressPct={Number(c.trainingStatus.progress_pct || 0)}
        modelsCount={c.models.length}
        totalCount={c.totalCount}
        refreshing={c.refreshing}
        state={c.state}
        loginTriggerRef={c.loginTriggerRef}
        engineerEntryFocusRef={c.engineerEntryFocusRef}
        onToggleTheme={() => c.setTheme((cur) => (cur === "light" ? "dark" : "light"))}
        onOpenAuthModal={() => c.setAuthModalOpen(true)}
        onSelectStep={c.setStep}
        onOpenRrAudit={() => c.setRrAuditOpen(true)}
        onOpenShowcase={() => {
          c.setShowShowcase(true)
          window.history.replaceState(null, "", "/?showcase=1")
        }}
        onRefresh={() => {
          void c.refresh(true)
          if (c.step === "records_settings" && c.step4Tab === "storage") {
            void c.loadStorageOverview()
          }
        }}
        onExitEngineer={() => c.lockEngineerSession("已返回作业员视图")}
      />

      <StationStatusBanners error={c.error} state={c.state} />

      {c.role === "operator" ? (
        <main className="content content-op">
          <OperatorView
            state={c.state}
            evidence={c.evidence}
            totalCount={c.totalCount}
            passCount={c.passCount}
            alarmCount={c.alarmCount}
            avgTaktTime={c.avgTakt}
            statsScope={c.statsScope}
            shutterKey={c.captureShutterSeq}
            onManualTrigger={() => void c.captureLiveFrame()}
            onResetAlarm={() => void c.simulateScenario("reset")}
          />
        </main>
      ) : (
        <>
          <main className="studio-workspace">
            {(c.step === "monitor" || c.step === "collect") && (
              <LiveStudioWorkspace
                mode={c.step}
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
                onSimulate={(scenario) => void c.simulateScenario(scenario)}
                onSwitchWorkMode={(mode) => void c.switchWorkMode(mode)}
                onToggleAuxRois={(show) => void c.toggleAuxRois(show)}
                onToggleMirror={(mirror) => void c.toggleMirrorHorizontal(mirror)}
                onManualCapture={() => void c.captureLiveFrame()}
                onRefresh={() => c.refresh(true)}
                onStorageChanged={c.loadStorageOverview}
                onConfirm={c.setConfirmDialog}
                flash={c.flash}
                onGoStep={(nextStep, subTab) => {
                  c.setStep(nextStep)
                  if (subTab) c.setStep4Tab(subTab)
                }}
              />
            )}

            {c.step === "train" && (
              <TrainDeployStep
                state={c.state}
                models={c.models}
                datasetSummary={c.datasetSummary}
                trainingStatus={c.trainingStatus}
                trainingError={c.trainingError}
                token={c.adminToken}
                flash={c.flash}
                onSaved={() => c.refresh(true)}
                onGoCollect={() => c.setStep("collect")}
              />
            )}

            {c.step === "records_settings" && (
              <RecordsSettingsStep
                activeSubTab={c.step4Tab}
                onChangeSubTab={c.setStep4Tab}
                state={c.state}
                config={c.config}
                history={c.history}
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
                mirrorHorizontal={c.mirrorHorizontal}
                togglingMirror={c.togglingMirror}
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
                onToggleAuxRois={(show) => void c.toggleAuxRois(show)}
                onToggleMirror={(mirror) => void c.toggleMirrorHorizontal(mirror)}
                onSwitchWorkMode={(mode) => void c.switchWorkMode(mode)}
                onGoStep={(nextStep, subTab) => {
                  c.setStep(nextStep)
                  if (subTab) c.setStep4Tab(subTab)
                }}
              />
            )}
          </main>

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

      {c.notice && (
        <div className="toast" role="status">
          <span>{c.notice}</span>
          <button type="button" onClick={() => c.setNotice("")} aria-label="关闭通知">
            <X size={16} aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  )
}

export default App
