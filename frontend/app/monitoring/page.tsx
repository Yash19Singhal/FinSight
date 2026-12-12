"use client";

import React, { useEffect, useState } from "react";
import { Upload } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Card, CardHeader, KpiCard } from "@/components/ui";

export default function MonitoringPage() {
  const { activeWorkspaceId, activeModel } = useWorkspace();
  const [mon, setMon] = useState<any>(null);
  const [batchEval, setBatchEval] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .monitoring(activeWorkspaceId, activeModel?.id)
      .then(setMon)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load monitoring"));
  }, [activeWorkspaceId, activeModel]);

  const handleUploadBatch = async (file: File | undefined | null) => {
    if (!file) return;
    setError(null);
    try {
      const res = await api.monitoringEvaluateBatch(activeWorkspaceId, file, activeModel?.id);
      setBatchEval(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Monitoring evaluation failed");
    }
  };

  const driftData = batchEval?.drift || mon?.drift;
  const gtPerf = batchEval?.ground_truth_performance || mon?.ground_truth_performance;

  const driftTone = (status: string) =>
    status === "Significant Drift" ? "red" : status === "Moderate Shift" ? "amber" : "green";

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">
          Prediction Monitoring & Drift Diagnostics
        </h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Distinguishes input data drift (PSI/KS), prediction score drift, and verified ground-truth model performance.
        </p>
      </div>

      <Banner
        tone="info"
        title="Governance Policy"
        message={mon?.auto_retrain_policy || "FinSight does not automatically retrain models without human analyst confirmation."}
      />

      {error && <Banner tone="error" message={error} />}

      {mon && (
        <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-5">
          <KpiCard label="Prediction Count" value={String(mon.prediction_count)} tone="blue" />
          <KpiCard label="Avg Risk Score" value={`${(mon.average_risk_score * 100).toFixed(2)}%`} />
          <KpiCard label="High-Risk Count" value={String(mon.high_risk_count)} tone="red" />
          <KpiCard label="Avg Latency" value={`${mon.average_latency_ms} ms`} />
          <KpiCard
            label="Data Drift Status"
            value={driftData?.overall_data_drift_status || "Stable"}
            tone={driftData?.overall_data_drift_status === "Significant Drift" ? "red" : driftData?.overall_data_drift_status === "Moderate Shift" ? "amber" : "green"}
          />
        </div>
      )}

      <Card>
        <CardHeader
          title="Evaluate Incoming / Labeled Monitoring Batch"
          subtitle="Upload an incoming CSV/XLSX/Parquet batch to measure live PSI drift and labeled ground-truth metrics"
        />
        <div className="p-4">
          <label className="flex cursor-pointer items-center justify-center gap-2 rounded-md border border-dashed border-slate-700 bg-[#090f1d] py-5 text-xs text-slate-300 hover:border-slate-500">
            <Upload className="h-4 w-4 text-blue-400" />
            <span>Upload incoming transaction batch (include target column to evaluate ground-truth precision/recall)</span>
            <input type="file" accept=".csv,.xlsx,.parquet" className="hidden" onChange={(e) => handleUploadBatch(e.target.files?.[0])} />
          </label>
        </div>
      </Card>

      {driftData && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader title="Numeric Feature Drift (PSI & KS)" subtitle="Reference evaluation split vs. current traffic" />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Feature</th>
                    <th className="px-3 py-2 text-right">Ref Mean</th>
                    <th className="px-3 py-2 text-right">Cur Mean</th>
                    <th className="px-3 py-2 text-right">PSI</th>
                    <th className="px-3 py-2">Severity</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {(driftData.numeric_drift || []).map((r: any) => (
                    <tr key={r.Feature}>
                      <td className="px-3 py-2 font-mono text-slate-200">{r.Feature}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r["Reference Mean"]}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{r["Current Mean"]}</td>
                      <td className="px-3 py-2 text-right font-mono">{r.PSI}</td>
                      <td className="px-3 py-2"><Badge variant={driftTone(r["Drift Warning"])}>{r["Drift Warning"]}</Badge></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card>
            <CardHeader title="Categorical & Missing-Value Drift" subtitle="Total Variation Distance & null-rate delta" />
            <div className="space-y-3 p-4 text-xs">
              {(driftData.categorical_drift || []).map((c: any) => (
                <div key={c.Feature} className="flex items-center justify-between rounded border border-slate-800 bg-[#090f1d] px-3 py-2">
                  <div>
                    <span className="font-mono text-slate-200">{c.Feature}</span>
                    <span className="ml-2 text-slate-500">TVD: {c["Total Variation Distance"]} | Unseen: {c["Unseen Categories"]}</span>
                  </div>
                  <Badge variant={driftTone(c["Drift Warning"])}>{c["Drift Warning"]}</Badge>
                </div>
              ))}
              {driftData.prediction_drift && (
                <div className="flex items-center justify-between rounded border border-slate-800 bg-[#090f1d] px-3 py-2">
                  <div>
                    <span className="font-semibold text-slate-200">Prediction Score Drift</span>
                    <span className="ml-2 text-slate-500">PSI: {driftData.prediction_drift.psi}</span>
                  </div>
                  <Badge variant={driftTone(driftData.prediction_drift.status)}>{driftData.prediction_drift.status}</Badge>
                </div>
              )}
            </div>
          </Card>
        </div>
      )}

      <Card>
        <CardHeader title="Ground-Truth Model Performance" subtitle="Computed strictly from verified labeled outcomes—never fabricated from unlabeled predictions" />
        <div className="p-4 text-xs">
          {gtPerf ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              <KpiCard label="Labeled Records" value={String(gtPerf.labeled_count || gtPerf.labeled_rows)} tone="blue" />
              <KpiCard label="PR-AUC" value={String(gtPerf.pr_auc)} tone="blue" />
              <KpiCard label="Precision" value={`${(gtPerf.precision * 100).toFixed(1)}%`} tone="green" />
              <KpiCard label="Recall" value={`${(gtPerf.recall * 100).toFixed(1)}%`} tone="amber" />
              <KpiCard label="F1-Score" value={String(gtPerf.f1_score)} />
            </div>
          ) : (
            <p className="text-slate-400">
              Insufficient verified ground-truth labels in recent traffic (confirm outcomes in Transaction Intelligence or upload a labeled batch above).
            </p>
          )}
        </div>
      </Card>
    </div>
  );
}
