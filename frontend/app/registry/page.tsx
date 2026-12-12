"use client";

import React, { useState } from "react";
import { CheckCircle2, RotateCcw, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Button, Card, CardHeader } from "@/components/ui";

export default function RegistryPage() {
  const { models, refreshWorkspace } = useWorkspace();
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<{ tone: "error" | "success"; text: string } | null>(null);

  const handleActivate = async (id: string, version: string) => {
    setStatusMsg(null);
    try {
      await api.activateModel(id);
      await refreshWorkspace();
      setStatusMsg({ tone: "success", text: `Model version ${version} is now active for inference.` });
    } catch (err) {
      setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Failed to activate model" });
    }
  };

  const handleDelete = async (id: string) => {
    setStatusMsg(null);
    try {
      await api.deleteModel(id);
      setConfirmDeleteId(null);
      await refreshWorkspace();
      setStatusMsg({ tone: "success", text: "Deleted staged model version and removed artifact." });
    } catch (err) {
      setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Failed to delete model" });
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">
          Model Registry & Lifecycle Management
        </h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Versioned model artifacts verified by SHA-256 provenance. Promote, roll back, or retire saved models safely.
        </p>
      </div>

      {statusMsg && <Banner tone={statusMsg.tone} message={statusMsg.text} />}

      <Card>
        <CardHeader title="Registered Model Versions" subtitle={`${models.length} persisted model version(s)`} />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Version</th>
                <th className="px-4 py-2.5">Algorithm</th>
                <th className="px-4 py-2.5">Task</th>
                <th className="px-4 py-2.5 text-right">PR-AUC / R2</th>
                <th className="px-4 py-2.5 text-right">Features</th>
                <th className="px-4 py-2.5">Status</th>
                <th className="px-4 py-2.5 text-right">Lifecycle Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {models.map((m) => (
                <tr key={m.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-3 font-mono font-semibold text-slate-100">{m.version}</td>
                  <td className="px-4 py-3 text-slate-200">{m.algorithm}</td>
                  <td className="px-4 py-3 text-slate-400">{m.task_type}</td>
                  <td className="px-4 py-3 text-right font-mono text-sky-400">
                    {m.metrics?.pr_auc ?? m.metrics?.r2 ?? m.metrics?.f1_score ?? "—"}
                  </td>
                  <td className="px-4 py-3 text-right tabular-nums text-slate-300">
                    {m.feature_schema?.raw_input_columns?.length ?? 0} raw
                  </td>
                  <td className="px-4 py-3">
                    {m.status === "active" ? (
                      <Badge variant="green">ACTIVE</Badge>
                    ) : (
                      <Badge variant="neutral">{m.status.toUpperCase()}</Badge>
                    )}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <div className="inline-flex items-center gap-2">
                      {m.status !== "active" ? (
                        <Button variant="secondary" onClick={() => handleActivate(m.id, m.version)}>
                          <RotateCcw className="h-3 w-3" /> Roll Back / Activate
                        </Button>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Production Active
                        </span>
                      )}
                      {m.status !== "active" && (
                        confirmDeleteId === m.id ? (
                          <Button variant="danger" onClick={() => handleDelete(m.id)}>
                            Confirm Delete
                          </Button>
                        ) : (
                          <Button variant="ghost" onClick={() => setConfirmDeleteId(m.id)}>
                            <Trash2 className="h-3.5 w-3.5 text-rose-400" />
                          </Button>
                        )
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
