"use client";

import React, { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Card, CardHeader } from "@/components/ui";
import type { ExperimentRun } from "@/lib/types";

export default function ExperimentsPage() {
  const { activeWorkspaceId } = useWorkspace();
  const [experiments, setExperiments] = useState<ExperimentRun[]>([]);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    api
      .listExperiments(activeWorkspaceId)
      .then((list) => {
        setExperiments(list);
        setCompareIds(list.slice(0, 2).map((e) => e.id));
      })
      .finally(() => setLoading(false));
  }, [activeWorkspaceId]);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-2), id]
    );
  };

  const selectedCompare = experiments.filter((e) => compareIds.includes(e.id));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">
          Experiment Comparison & Lineage
        </h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Select up to 3 experiment runs to compare feature configurations, hyperparameters, and evaluation metrics side-by-side.
        </p>
      </div>

      {loading ? (
        <div className="h-64 animate-pulse rounded-lg border border-slate-800 bg-[#0c1322]" />
      ) : experiments.length === 0 ? (
        <Banner tone="info" message="No experiments recorded yet. Run training in ML Workbench." />
      ) : (
        <>
          {selectedCompare.length > 0 && (
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              {selectedCompare.map((exp) => (
                <Card key={exp.id} className="p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-sm font-semibold text-slate-100">{exp.model_name}</div>
                      <div className="text-[11px] font-mono text-slate-500">{exp.id}</div>
                    </div>
                    {exp.is_selected ? <Badge variant="green">Selected</Badge> : <Badge>{exp.model_version}</Badge>}
                  </div>
                  <div className="grid grid-cols-2 gap-2 rounded border border-slate-800 bg-[#090f1d] p-2.5 text-xs">
                    <div>
                      <span className="text-slate-500">PR-AUC:</span>{" "}
                      <span className="font-mono text-sky-400">{exp.metrics.pr_auc ?? "—"}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">ROC-AUC:</span>{" "}
                      <span className="font-mono text-slate-200">{exp.metrics.roc_auc ?? "—"}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">Precision:</span>{" "}
                      <span className="font-mono text-slate-200">{exp.metrics.precision ?? "—"}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">Recall:</span>{" "}
                      <span className="font-mono text-slate-200">{exp.metrics.recall ?? "—"}</span>
                    </div>
                  </div>
                  <div className="text-[11px] text-slate-400 space-y-1">
                    <div><strong>Split:</strong> {exp.split_strategy}</div>
                    <div><strong>Duration:</strong> {exp.training_duration_sec}s</div>
                    <div><strong>Feature Config:</strong> {JSON.stringify(exp.feature_config).slice(0, 110)}...</div>
                  </div>
                </Card>
              ))}
            </div>
          )}

          <Card>
            <CardHeader title="All Experiment Runs" subtitle="Click rows to toggle side-by-side comparison" />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">Compare</th>
                    <th className="px-4 py-2.5">Model</th>
                    <th className="px-4 py-2.5">Task</th>
                    <th className="px-4 py-2.5 text-right">PR-AUC / R2</th>
                    <th className="px-4 py-2.5 text-right">Precision</th>
                    <th className="px-4 py-2.5 text-right">Recall</th>
                    <th className="px-4 py-2.5 text-right">Duration</th>
                    <th className="px-4 py-2.5">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {experiments.map((exp) => (
                    <tr
                      key={exp.id}
                      onClick={() => toggleCompare(exp.id)}
                      className={`cursor-pointer ${compareIds.includes(exp.id) ? "bg-blue-600/15" : "hover:bg-slate-800/30"}`}
                    >
                      <td className="px-4 py-2.5">
                        <input type="checkbox" checked={compareIds.includes(exp.id)} readOnly />
                      </td>
                      <td className="px-4 py-2.5 font-medium text-slate-100">{exp.model_name}</td>
                      <td className="px-4 py-2.5 text-slate-400">{exp.task_type}</td>
                      <td className="px-4 py-2.5 text-right font-mono text-sky-400">
                        {exp.metrics.pr_auc ?? exp.metrics.r2 ?? exp.metrics.anomaly_count ?? "—"}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-300">{exp.metrics.precision ?? "—"}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-300">{exp.metrics.recall ?? "—"}</td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-400">{exp.training_duration_sec}s</td>
                      <td className="px-4 py-2.5 text-slate-500">{exp.created_at?.slice(0, 19).replace("T", " ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
