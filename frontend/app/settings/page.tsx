"use client";

import React, { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Banner, Button, Card, CardHeader } from "@/components/ui";

export default function SettingsPage() {
  const { policy, setPolicy, refreshWorkspace, setActiveWorkspaceId } = useWorkspace();
  const [localPolicy, setLocalPolicy] = useState(policy);
  const [wsName, setWsName] = useState("");
  const [wsDesc, setWsDesc] = useState("");
  const [health, setHealth] = useState<any>(null);
  const [msg, setMsg] = useState<string | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => null);
  }, []);

  const handleSavePolicy = (e: React.FormEvent) => {
    e.preventDefault();
    setPolicy(localPolicy);
    setMsg("Decision engine thresholds and cost assumptions updated for this session.");
  };

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!wsName.trim()) return;
    const created = await api.createWorkspace(wsName, wsDesc);
    await refreshWorkspace();
    setActiveWorkspaceId(created.id);
    setWsName("");
    setWsDesc("");
    setMsg(`Created workspace '${created.name}'.`);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">
          Platform & Decision Policy Settings
        </h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Configure decision thresholds, financial cost assumptions, and multi-workspace isolation.
        </p>
      </div>

      {msg && <Banner tone="success" message={msg} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Decision Engine & Cost Policy" subtitle="Illustrative defaults — calibrate using Cost Threshold Optimizer" />
          <form onSubmit={handleSavePolicy} className="space-y-3 p-4 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Low Risk Cutoff (Approve &lt;)</label>
                <input
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.60"
                  value={localPolicy.lowThreshold}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, lowThreshold: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">High Risk Cutoff (Decline &gt;=)</label>
                <input
                  type="number"
                  step="0.05"
                  min="0.30"
                  max="0.95"
                  value={localPolicy.highThreshold}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, highThreshold: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">False Positive Cost ($)</label>
                <input
                  type="number"
                  value={localPolicy.fpCost}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, fpCost: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Investigation Cost ($)</label>
                <input
                  type="number"
                  value={localPolicy.investigationCost}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, investigationCost: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Default FN Loss ($)</label>
                <input
                  type="number"
                  value={localPolicy.fnCost}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, fnCost: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Risk Tolerance (0–1)</label>
                <input
                  type="number"
                  step="0.1"
                  min="0"
                  max="1"
                  value={localPolicy.riskTolerance}
                  onChange={(e) => setLocalPolicy({ ...localPolicy, riskTolerance: parseFloat(e.target.value) })}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                />
              </div>
            </div>
            <Button type="submit">Save Decision Policy</Button>
          </form>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader title="Create New Workspace" subtitle="Isolate datasets, models, and audit logs per business unit" />
            <form onSubmit={handleCreateWorkspace} className="space-y-3 p-4 text-xs">
              <input
                value={wsName}
                onChange={(e) => setWsName(e.target.value)}
                placeholder="Workspace name (e.g., Card Issuing EMEA)"
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              />
              <input
                value={wsDesc}
                onChange={(e) => setWsDesc(e.target.value)}
                placeholder="Description"
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              />
              <Button type="submit" variant="secondary">Create Workspace</Button>
            </form>
          </Card>

          <Card>
            <CardHeader title="System Runtime & Persistence" />
            <div className="space-y-1.5 p-4 text-xs text-slate-300">
              <div><strong>API Version:</strong> {health?.version || "2.0.0"}</div>
              <div><strong>Database Engine:</strong> {health?.database_dialect || "sqlite"} (PostgreSQL-compatible via DATABASE_URL)</div>
              <div><strong>XGBoost Available:</strong> {String(health?.xgboost_available ?? true)}</div>
              <div><strong>SMOTE Available:</strong> {String(health?.smote_available ?? true)}</div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
