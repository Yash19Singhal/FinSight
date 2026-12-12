"use client";

import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Card, CardHeader } from "@/components/ui";
import type { PredictionRecord } from "@/lib/types";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c1322",
  border: "1px solid #1e293b",
  borderRadius: "6px",
  fontSize: "12px",
  color: "#f1f5f9",
};

export default function ExplainabilityPage() {
  const { activeWorkspaceId, models, activeModel } = useWorkspace();
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [predictions, setPredictions] = useState<PredictionRecord[]>([]);
  const [selectedPredId, setSelectedPredId] = useState<string>("");
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (activeModel && !selectedModelId) {
      setSelectedModelId(activeModel.id);
    }
  }, [activeModel, selectedModelId]);

  useEffect(() => {
    api
      .listInvestigations({ workspaceId: activeWorkspaceId, page: 1, pageSize: 25 })
      .then((res) => setPredictions(res.items))
      .catch(() => null);
  }, [activeWorkspaceId]);

  useEffect(() => {
    setLoading(true);
    api
      .explainability(activeWorkspaceId, selectedModelId || undefined, selectedPredId || undefined)
      .then((res) => {
        setData(res);
        setError(null);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to compute explanations"))
      .finally(() => setLoading(false));
  }, [activeWorkspaceId, selectedModelId, selectedPredId]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Explainable AI & Risk Attribution
          </h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Global feature importance and per-transaction SHAP / local risk contributor breakdown.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <select
            value={selectedModelId}
            onChange={(e) => setSelectedModelId(e.target.value)}
            className="rounded border border-slate-700 bg-[#0c1322] px-2.5 py-1.5 text-slate-200"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.algorithm} ({m.version})
              </option>
            ))}
          </select>
          <select
            value={selectedPredId}
            onChange={(e) => setSelectedPredId(e.target.value)}
            className="rounded border border-slate-700 bg-[#0c1322] px-2.5 py-1.5 text-slate-200"
          >
            <option value="">Highest-Risk Evaluation Transaction</option>
            {predictions.map((p) => (
              <option key={p.id} value={p.id}>
                {p.transaction_ref} ({(p.fraud_probability * 100).toFixed(1)}% • ${p.amount.toLocaleString()})
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <Banner tone="error" message={error} />}

      {loading || !data ? (
        <div className="h-80 animate-pulse rounded-lg border border-slate-800 bg-[#0c1322]" />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader
              title={`Global Feature Importance — ${data.algorithm} ${data.model_version}`}
              subtitle={data.global_method}
              action={<Badge variant={data.global_is_shap ? "green" : "amber"}>{data.global_is_shap ? "SHAP" : "Fallback"}</Badge>}
            />
            <div className="h-80 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={[...(data.global_importance || [])].slice(0, 12).reverse()} layout="vertical">
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="Feature" type="category" width={160} stroke="#64748b" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Bar dataKey="Importance" fill="#3b82f6" radius={[0, 3, 3, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>

          <Card>
            <CardHeader
              title={`Local Drivers — ${data.local_tx_ref} (${(data.local_probability * 100).toFixed(1)}%)`}
              subtitle={data.local_method}
              action={<Badge variant={data.local_is_shap ? "green" : "amber"}>{data.local_is_shap ? "SHAP" : "Fallback"}</Badge>}
            />
            <div className="h-80 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={[...(data.local_contributions || [])].reverse()} layout="vertical">
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                  <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="Feature" type="category" width={160} stroke="#64748b" tick={{ fontSize: 10 }} />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Bar dataKey="Contribution">
                    {[...(data.local_contributions || [])].reverse().map((entry: any, idx: number) => (
                      <Cell key={idx} fill={entry.Contribution >= 0 ? "#ef4444" : "#10b981"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}

      {data && (
        <Card className="p-4">
          <div className="mb-2 text-xs font-semibold text-slate-200">
            Plain-Language Risk Drivers for {data.local_tx_ref}
          </div>
          <ul className="space-y-1 text-xs text-slate-300">
            {(data.human_reasons || []).map((r: string, i: number) => (
              <li key={i}>• {r}</li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}
