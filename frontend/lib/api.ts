import type {
  AuditLogEntry,
  DatasetRecord,
  ExperimentRun,
  ModelVersion,
  PredictionRecord,
  WizardConfig,
  Workspace,
} from "./types";

const API_PREFIX = "/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_PREFIX}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<{ status: string; version: string; database_dialect: string }>("/health"),

  overview: (workspaceId: string) =>
    request<any>(`/overview?workspace_id=${encodeURIComponent(workspaceId)}`),

  listWorkspaces: () => request<Workspace[]>("/workspaces"),
  createWorkspace: (name: string, description: string) =>
    request<Workspace>("/workspaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    }),

  listDatasets: (workspaceId: string) =>
    request<DatasetRecord[]>(`/datasets?workspace_id=${encodeURIComponent(workspaceId)}`),

  uploadDataset: (workspaceId: string, file: File) => {
    const fd = new FormData();
    fd.append("workspace_id", workspaceId);
    fd.append("file", file);
    return request<DatasetRecord>("/datasets/upload", { method: "POST", body: fd });
  },

  createDemoDataset: (workspaceId: string, nRows = 12000) =>
    request<DatasetRecord>(
      `/datasets/demo?workspace_id=${encodeURIComponent(workspaceId)}&n_rows=${nRows}`,
      { method: "POST" }
    ),

  previewDataset: (datasetId: string, limit = 40, offset = 0) =>
    request<{ dataset_id: string; columns: string[]; total_rows: number; rows: Record<string, any>[] }>(
      `/datasets/${encodeURIComponent(datasetId)}/preview?limit=${limit}&offset=${offset}`
    ),

  datasetEda: (datasetId: string, targetCol?: string | null) =>
    request<any>(
      `/datasets/${encodeURIComponent(datasetId)}/eda${
        targetCol ? `?target_col=${encodeURIComponent(targetCol)}` : ""
      }`
    ),

  saveWizardConfig: (datasetId: string, config: WizardConfig) =>
    request<DatasetRecord>(`/datasets/${encodeURIComponent(datasetId)}/wizard`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),

  checkCompatibility: (workspaceId: string, file: File, modelId?: string) => {
    const fd = new FormData();
    fd.append("workspace_id", workspaceId);
    if (modelId) fd.append("model_id", modelId);
    fd.append("file", file);
    return request<any>("/datasets/compatibility-check", { method: "POST", body: fd });
  },

  workbenchOptions: () => request<any>("/workbench/options"),

  trainModels: (payload: Record<string, unknown>) =>
    request<{ experiments: ExperimentRun[]; registered_model: ModelVersion | null; best_model_name: string | null }>(
      "/workbench/train",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),

  listExperiments: (workspaceId: string) =>
    request<ExperimentRun[]>(`/experiments?workspace_id=${encodeURIComponent(workspaceId)}`),

  listModels: (workspaceId: string) =>
    request<ModelVersion[]>(`/models?workspace_id=${encodeURIComponent(workspaceId)}`),

  activateModel: (modelId: string) =>
    request<ModelVersion>(`/models/${encodeURIComponent(modelId)}/activate`, { method: "POST" }),

  deleteModel: (modelId: string) =>
    request<{ status: string; model_id: string }>(`/models/${encodeURIComponent(modelId)}`, {
      method: "DELETE",
    }),

  predictSingle: (payload: Record<string, unknown>) =>
    request<any>("/predictions/single", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  predictBulk: (
    workspaceId: string,
    file: File,
    lowThreshold: number,
    highThreshold: number,
    modelId?: string
  ) => {
    const fd = new FormData();
    fd.append("workspace_id", workspaceId);
    fd.append("low_threshold", String(lowThreshold));
    fd.append("high_threshold", String(highThreshold));
    if (modelId) fd.append("model_id", modelId);
    fd.append("file", file);
    return request<any>("/predictions/bulk", { method: "POST", body: fd });
  },

  thresholdAnalysis: (workspaceId: string, payload: Record<string, unknown>) =>
    request<any>(`/decisions/threshold-analysis?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  explainability: (workspaceId: string, modelId?: string, predictionId?: string) => {
    const params = new URLSearchParams({ workspace_id: workspaceId });
    if (modelId) params.set("model_id", modelId);
    if (predictionId) params.set("prediction_id", predictionId);
    return request<any>(`/explainability?${params.toString()}`);
  },

  monitoring: (workspaceId: string, modelId?: string) => {
    const params = new URLSearchParams({ workspace_id: workspaceId });
    if (modelId) params.set("model_id", modelId);
    return request<any>(`/monitoring?${params.toString()}`);
  },

  monitoringEvaluateBatch: (workspaceId: string, file: File, modelId?: string) => {
    const fd = new FormData();
    fd.append("workspace_id", workspaceId);
    if (modelId) fd.append("model_id", modelId);
    fd.append("file", file);
    return request<any>("/monitoring/evaluate-batch", { method: "POST", body: fd });
  },

  listInvestigations: (params: {
    workspaceId: string;
    riskLevel?: string;
    analystStatus?: string;
    search?: string;
    page?: number;
    pageSize?: number;
  }) => {
    const qs = new URLSearchParams({
      workspace_id: params.workspaceId,
      page: String(params.page ?? 1),
      page_size: String(params.pageSize ?? 15),
    });
    if (params.riskLevel && params.riskLevel !== "ALL") qs.set("risk_level", params.riskLevel);
    if (params.analystStatus && params.analystStatus !== "ALL") qs.set("analyst_status", params.analystStatus);
    if (params.search?.trim()) qs.set("search", params.search.trim());
    return request<{
      items: PredictionRecord[];
      total: number;
      page: number;
      page_size: number;
      total_pages: number;
    }>(`/investigations?${qs.toString()}`);
  },

  getInvestigationDetail: (predictionId: string) =>
    request<PredictionRecord>(`/investigations/${encodeURIComponent(predictionId)}`),

  updateInvestigation: (predictionId: string, payload: Record<string, unknown>) =>
    request<PredictionRecord>(`/investigations/${encodeURIComponent(predictionId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listAuditLogs: (workspaceId: string, actionType?: string) => {
    const qs = new URLSearchParams({ workspace_id: workspaceId, limit: "150" });
    if (actionType && actionType !== "ALL") qs.set("action_type", actionType);
    return request<{ items: AuditLogEntry[]; total: number }>(`/audit-logs?${qs.toString()}`);
  },
};
