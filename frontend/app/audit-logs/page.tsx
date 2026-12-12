"use client";

import React, { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Card, CardHeader } from "@/components/ui";
import type { AuditLogEntry } from "@/lib/types";

export default function AuditLogsPage() {
  const { activeWorkspaceId } = useWorkspace();
  const [logs, setLogs] = useState<AuditLogEntry[]>([]);
  const [actionFilter, setActionFilter] = useState("ALL");

  useEffect(() => {
    api
      .listAuditLogs(activeWorkspaceId, actionFilter)
      .then((res) => setLogs(res.items))
      .catch(() => setLogs([]));
  }, [activeWorkspaceId, actionFilter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">Audit Logs</h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Immutable operational history across dataset ingestion, model training, registry promotions, and analyst investigations.
          </p>
        </div>
        <select
          value={actionFilter}
          onChange={(e) => setActionFilter(e.target.value)}
          className="rounded border border-slate-700 bg-[#0c1322] px-3 py-1.5 text-xs text-slate-200"
        >
          <option value="ALL">All Event Types</option>
          <option value="DATASET_INGESTED">DATASET_INGESTED</option>
          <option value="DATASET_CONFIGURED">DATASET_CONFIGURED</option>
          <option value="TRAINING_COMPLETED">TRAINING_COMPLETED</option>
          <option value="MODEL_REGISTERED">MODEL_REGISTERED</option>
          <option value="MODEL_ACTIVATED">MODEL_ACTIVATED</option>
          <option value="INVESTIGATION_UPDATED">INVESTIGATION_UPDATED</option>
          <option value="BULK_SCORING">BULK_SCORING</option>
        </select>
      </div>

      <Card>
        <CardHeader title="Workspace Governance Trail" subtitle={`${logs.length} recent audit events`} />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Timestamp</th>
                <th className="px-4 py-2.5">Actor</th>
                <th className="px-4 py-2.5">Action</th>
                <th className="px-4 py-2.5">Entity</th>
                <th className="px-4 py-2.5">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {logs.map((log) => (
                <tr key={log.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2.5 font-mono text-[11px] text-slate-400">
                    {log.created_at?.slice(0, 19).replace("T", " ")}
                  </td>
                  <td className="px-4 py-2.5 text-slate-200">{log.actor}</td>
                  <td className="px-4 py-2.5"><Badge variant="blue">{log.action_type}</Badge></td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-slate-300">
                    {log.entity_type}: {log.entity_id}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-slate-400">
                    {JSON.stringify(log.details)}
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
