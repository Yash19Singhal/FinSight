"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { DatasetRecord, ModelVersion, Workspace } from "@/lib/types";

interface PolicySettings {
  lowThreshold: number;
  highThreshold: number;
  fpCost: number;
  fnCost: number;
  investigationCost: number;
  riskTolerance: number;
}

interface WorkspaceContextValue {
  workspaces: Workspace[];
  activeWorkspaceId: string;
  setActiveWorkspaceId: (id: string) => void;
  datasets: DatasetRecord[];
  activeDataset: DatasetRecord | null;
  selectedDatasetId: string | null;
  setSelectedDatasetId: (id: string) => void;
  models: ModelVersion[];
  activeModel: ModelVersion | null;
  driftStatus: string;
  policy: PolicySettings;
  setPolicy: (p: PolicySettings) => void;
  refreshWorkspace: () => Promise<void>;
  loadingContext: boolean;
}

const DEFAULT_POLICY: PolicySettings = {
  lowThreshold: 0.2,
  highThreshold: 0.7,
  fpCost: 15,
  fnCost: 500,
  investigationCost: 25,
  riskTolerance: 0.5,
};

const WorkspaceContext = createContext<WorkspaceContextValue | undefined>(undefined);

export function WorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string>("ws_default");
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [driftStatus, setDriftStatus] = useState<string>("Stable");
  const [policy, setPolicy] = useState<PolicySettings>(DEFAULT_POLICY);
  const [loadingContext, setLoadingContext] = useState<boolean>(true);

  const refreshWorkspace = useCallback(async () => {
    setLoadingContext(true);
    try {
      const [wsList, dsList, mdlList, mon] = await Promise.all([
        api.listWorkspaces(),
        api.listDatasets(activeWorkspaceId),
        api.listModels(activeWorkspaceId),
        api.monitoring(activeWorkspaceId).catch(() => null),
      ]);
      setWorkspaces(wsList);
      setDatasets(dsList);
      setModels(mdlList);
      if (mon?.drift?.overall_data_drift_status) {
        setDriftStatus(mon.drift.overall_data_drift_status);
      }
      if (dsList.length > 0) {
        setSelectedDatasetId((prev) =>
          prev && dsList.some((d) => d.id === prev) ? prev : dsList[0].id
        );
      } else {
        setSelectedDatasetId(null);
      }
    } catch {
      // Errors surfaced by active pages
    } finally {
      setLoadingContext(false);
    }
  }, [activeWorkspaceId]);

  useEffect(() => {
    refreshWorkspace();
  }, [refreshWorkspace]);

  const activeDataset =
    datasets.find((d) => d.id === selectedDatasetId) || (datasets.length > 0 ? datasets[0] : null);
  const activeModel =
    models.find((m) => m.status === "active") || (models.length > 0 ? models[0] : null);

  return (
    <WorkspaceContext.Provider
      value={{
        workspaces,
        activeWorkspaceId,
        setActiveWorkspaceId,
        datasets,
        activeDataset,
        selectedDatasetId,
        setSelectedDatasetId,
        models,
        activeModel,
        driftStatus,
        policy,
        setPolicy,
        refreshWorkspace,
        loadingContext,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error("useWorkspace must be used inside WorkspaceProvider");
  return ctx;
}
