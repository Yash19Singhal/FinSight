"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Download, Search, ShieldCheck, Upload } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import {
  ActionPill,
  Badge,
  Banner,
  Button,
  Card,
  CardHeader,
  KpiCard,
  RiskPill,
} from "@/components/ui";
import type { PredictionRecord } from "@/lib/types";

export default function TransactionsPage() {
  const { activeWorkspaceId, activeModel, policy } = useWorkspace();

  const [tab, setTab] = useState<"single" | "bulk" | "threshold" | "queue">("queue");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Single inference state
  const [formFeatures, setFormFeatures] = useState<Record<string, string>>({
    step: "410",
    type: "TRANSFER",
    amount: "325000",
    oldbalanceOrg: "325000",
    oldbalanceDest: "0",
  });
  const [singleResult, setSingleResult] = useState<any>(null);
  const [scoringSingle, setScoringSingle] = useState(false);

  // Bulk inference state
  const [bulkResult, setBulkResult] = useState<any>(null);
  const [scoringBulk, setScoringBulk] = useState(false);

  // Cost-sensitive threshold optimization state
  const [thresholdAnalysis, setThresholdAnalysis] = useState<any>(null);

  // Investigation Queue state
  const [queueData, setQueueData] = useState<{ items: PredictionRecord[]; total: number; total_pages: number }>({
    items: [],
    total: 0,
    total_pages: 1,
  });
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [selectedDetail, setSelectedDetail] = useState<PredictionRecord | null>(null);
  const [analystStatus, setAnalystStatus] = useState("CONFIRMED_FRAUD");
  const [analystAction, setAnalystAction] = useState("DECLINE");
  const [analystNote, setAnalystNote] = useState("");

  useEffect(() => {
    if (!activeModel?.feature_schema?.raw_input_columns) return;
    const cols = activeModel.feature_schema.raw_input_columns;
    if (!cols.includes("oldbalanceOrg")) {
      const init: Record<string, string> = {};
      cols.forEach((c) => {
        init[c] = activeModel.feature_schema.numeric_columns.includes(c) ? "100" : "STANDARD";
      });
      setFormFeatures(init);
    }
  }, [activeModel]);

  const loadQueue = useCallback(async () => {
    try {
      const res = await api.listInvestigations({
        workspaceId: activeWorkspaceId,
        riskLevel: riskFilter,
        analystStatus: statusFilter,
        search,
        page,
        pageSize: 12,
      });
      setQueueData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load queue");
    }
  }, [activeWorkspaceId, riskFilter, statusFilter, search, page]);

  useEffect(() => {
    loadQueue();
  }, [loadQueue]);

  const handleScoreSingle = async (e: React.FormEvent) => {
    e.preventDefault();
    setScoringSingle(true);
    setError(null);
    try {
      const parsed: Record<string, unknown> = {};
      Object.entries(formFeatures).forEach(([k, v]) => {
        const isNum = activeModel?.feature_schema?.numeric_columns?.includes(k) || ["step", "amount", "oldbalanceOrg", "oldbalanceDest"].includes(k);
        parsed[k] = isNum ? Number(v) : v;
      });
      const res = await api.predictSingle({
        workspace_id: activeWorkspaceId,
        model_id: activeModel?.id,
        features: parsed,
        low_threshold: policy.lowThreshold,
        high_threshold: policy.highThreshold,
      });
      setSingleResult(res);
      setNotice(`Scored ${res.transaction_ref} in ${res.latency_ms} ms and logged to audit queue.`);
      loadQueue();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setScoringSingle(false);
    }
  };

  const handleBulkFile = async (file: File | undefined | null) => {
    if (!file) return;
    setScoringBulk(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.predictBulk(
        activeWorkspaceId,
        file,
        policy.lowThreshold,
        policy.highThreshold,
        activeModel?.id
      );
      setBulkResult(res);
      setNotice(`Scored ${res.rows_scored.toLocaleString()} unlabeled rows using ${res.algorithm} ${res.model_version}.`);
      loadQueue();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Bulk scoring failed");
    } finally {
      setScoringBulk(false);
    }
  };

  const handleRunThresholdAnalysis = async () => {
    setError(null);
    try {
      const res = await api.thresholdAnalysis(activeWorkspaceId, {
        model_id: activeModel?.id,
        fp_cost: policy.fpCost,
        fn_cost: policy.fnCost,
        investigation_cost: policy.investigationCost,
        low_threshold: policy.lowThreshold,
        risk_tolerance: policy.riskTolerance,
      });
      setThresholdAnalysis(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Threshold analysis failed");
    }
  };

  const handleInspectRow = async (id: string) => {
    try {
      const detail = await api.getInvestigationDetail(id);
      setSelectedDetail(detail);
      setAnalystStatus(detail.analyst_status);
      setAnalystAction(detail.recommended_action === "APPROVE" ? "APPROVE" : "DECLINE");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load transaction detail");
    }
  };

  const handleSaveDisposition = async () => {
    if (!selectedDetail) return;
    try {
      const updated = await api.updateInvestigation(selectedDetail.id, {
        analyst_name: "Lead Risk Analyst",
        analyst_status: analystStatus,
        analyst_action: analystAction,
        note: analystNote,
      });
      setSelectedDetail(updated);
      setAnalystNote("");
      setNotice(`Updated investigation ${updated.transaction_ref} (${updated.analyst_status}).`);
      loadQueue();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save analyst decision");
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Transaction Risk Intelligence & Investigation
          </h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Score single or unlabeled batch transactions, optimize cost-sensitive thresholds, and adjudicate flagged records.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 rounded-lg border border-slate-800 bg-[#0c1322] p-1">
          {[
            { id: "queue", label: "Investigation Queue" },
            { id: "single", label: "Single Scoring" },
            { id: "bulk", label: "Unlabeled Bulk Scoring" },
            { id: "threshold", label: "Cost Threshold Optimizer" },
          ].map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id as typeof tab)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === t.id ? "bg-blue-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {error && <Banner tone="error" title="Action Blocked" message={error} />}
      {notice && <Banner tone="success" message={notice} />}

      {tab === "queue" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Card className="lg:col-span-7">
            <CardHeader
              title="Transaction Prediction History"
              subtitle={`${queueData.total.toLocaleString()} persisted records`}
              action={
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                    <input
                      value={search}
                      onChange={(e) => {
                        setSearch(e.target.value);
                        setPage(1);
                      }}
                      placeholder="Search ref or type..."
                      className="rounded border border-slate-700 bg-[#090f1d] pl-8 pr-2.5 py-1 text-xs text-slate-200"
                    />
                  </div>
                  <select
                    value={riskFilter}
                    onChange={(e) => {
                      setRiskFilter(e.target.value);
                      setPage(1);
                    }}
                    className="rounded border border-slate-700 bg-[#090f1d] px-2 py-1 text-xs text-slate-200"
                  >
                    <option value="ALL">All Risks</option>
                    <option value="HIGH">HIGH</option>
                    <option value="MEDIUM">MEDIUM</option>
                    <option value="LOW">LOW</option>
                  </select>
                  <select
                    value={statusFilter}
                    onChange={(e) => {
                      setStatusFilter(e.target.value);
                      setPage(1);
                    }}
                    className="rounded border border-slate-700 bg-[#090f1d] px-2 py-1 text-xs text-slate-200"
                  >
                    <option value="ALL">All Statuses</option>
                    <option value="OPEN">OPEN</option>
                    <option value="CONFIRMED_FRAUD">CONFIRMED_FRAUD</option>
                    <option value="CONFIRMED_LEGIT">CONFIRMED_LEGIT</option>
                    <option value="ESCALATED">ESCALATED</option>
                  </select>
                </div>
              }
            />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Tx Ref</th>
                    <th className="px-3 py-2">Type</th>
                    <th className="px-3 py-2 text-right">Amount</th>
                    <th className="px-3 py-2 text-right">Score</th>
                    <th className="px-3 py-2">Decision</th>
                    <th className="px-3 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {queueData.items.map((item) => (
                    <tr
                      key={item.id}
                      onClick={() => handleInspectRow(item.id)}
                      className={`cursor-pointer ${
                        selectedDetail?.id === item.id ? "bg-blue-600/15" : "hover:bg-slate-800/40"
                      }`}
                    >
                      <td className="px-3 py-2 font-mono text-slate-200">{item.transaction_ref}</td>
                      <td className="px-3 py-2 text-slate-300">{item.tx_type}</td>
                      <td className="px-3 py-2 text-right tabular-nums">${item.amount.toLocaleString()}</td>
                      <td className="px-3 py-2 text-right tabular-nums font-semibold">
                        {(item.fraud_probability * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2"><ActionPill action={item.recommended_action} /></td>
                      <td className="px-3 py-2"><Badge>{item.analyst_status}</Badge></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="flex items-center justify-between border-t border-slate-800 px-4 py-2.5 text-xs text-slate-400">
              <span>Page {page} of {queueData.total_pages}</span>
              <div className="flex gap-2">
                <Button variant="secondary" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>Prev</Button>
                <Button variant="secondary" disabled={page >= queueData.total_pages} onClick={() => setPage((p) => p + 1)}>Next</Button>
              </div>
            </div>
          </Card>

          <Card className="lg:col-span-5">
            <CardHeader title="Investigation Detail Panel" subtitle="Inspect explanations & record analyst decision" />
            {selectedDetail ? (
              <div className="space-y-4 p-4 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-sm font-semibold text-slate-100">{selectedDetail.transaction_ref}</div>
                    <div className="text-slate-400">Model {selectedDetail.model_version} • {selectedDetail.latency_ms} ms</div>
                  </div>
                  <div className="flex items-center gap-2">
                    <RiskPill level={selectedDetail.risk_level} />
                    <ActionPill action={selectedDetail.recommended_action} />
                  </div>
                </div>

                <div className="rounded border border-slate-800 bg-[#090f1d] p-3">
                  <div className="mb-1.5 font-semibold text-slate-200">
                    Top Drivers ({selectedDetail.explanation_summary?.method_label || "Model Inference"})
                  </div>
                  <ul className="space-y-1 text-slate-300">
                    {(selectedDetail.explanation_summary?.human_reasons || ["Inspect full breakdown in Explainability tab."]).map((r, i) => (
                      <li key={i}>• {r}</li>
                    ))}
                  </ul>
                </div>

                <div className="space-y-2 border-t border-slate-800 pt-3">
                  <div className="font-semibold text-slate-200">Record Analyst Disposition</div>
                  <div className="grid grid-cols-2 gap-2">
                    <select
                      value={analystStatus}
                      onChange={(e) => setAnalystStatus(e.target.value)}
                      className="rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                    >
                      <option value="CONFIRMED_FRAUD">CONFIRMED_FRAUD (Label = 1)</option>
                      <option value="CONFIRMED_LEGIT">CONFIRMED_LEGIT (Label = 0)</option>
                      <option value="ESCALATED">ESCALATED</option>
                      <option value="OPEN">OPEN</option>
                    </select>
                    <select
                      value={analystAction}
                      onChange={(e) => setAnalystAction(e.target.value)}
                      className="rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                    >
                      <option value="DECLINE">DECLINE</option>
                      <option value="MANUAL REVIEW">MANUAL REVIEW</option>
                      <option value="APPROVE">APPROVE</option>
                      <option value="ESCALATE">ESCALATE</option>
                    </select>
                  </div>
                  <textarea
                    rows={2}
                    value={analystNote}
                    onChange={(e) => setAnalystNote(e.target.value)}
                    placeholder="Add analyst investigation notes..."
                    className="w-full rounded border border-slate-700 bg-[#090f1d] p-2 text-slate-200"
                  />
                  <Button onClick={handleSaveDisposition}>
                    <ShieldCheck className="h-3.5 w-3.5" /> Save Analyst Decision
                  </Button>
                </div>

                {(selectedDetail.notes?.length || 0) > 0 && (
                  <div className="space-y-1.5 border-t border-slate-800 pt-3">
                    <div className="font-semibold text-slate-300">Audit Notes</div>
                    {selectedDetail.notes?.map((n) => (
                      <div key={n.id} className="rounded border border-slate-800/80 bg-[#090f1d] p-2 text-[11px]">
                        <span className="font-medium text-blue-300">{n.analyst_name}</span> ({n.decision}): {n.note}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="p-6 text-center text-xs text-slate-500">
                Select any transaction row from the queue to inspect drivers and record an analyst disposition.
              </div>
            )}
          </Card>
        </div>
      )}

      {tab === "single" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Card className="lg:col-span-5">
            <CardHeader
              title="Real-Time Transaction Scoring"
              subtitle={`Active model: ${activeModel?.algorithm} (${activeModel?.version})`}
            />
            <form onSubmit={handleScoreSingle} className="space-y-3 p-4 text-xs">
              {Object.keys(formFeatures).map((col) => (
                <div key={col}>
                  <label className="mb-1 block text-slate-400">{col}</label>
                  {col === "type" ? (
                    <select
                      value={formFeatures[col]}
                      onChange={(e) => setFormFeatures({ ...formFeatures, [col]: e.target.value })}
                      className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                    >
                      {["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"].map((t) => (
                        <option key={t} value={t}>{t}</option>
                      ))}
                    </select>
                  ) : (
                    <input
                      value={formFeatures[col]}
                      onChange={(e) => setFormFeatures({ ...formFeatures, [col]: e.target.value })}
                      className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
                    />
                  )}
                </div>
              ))}
              <div className="flex gap-2 pt-2">
                <Button type="submit" disabled={scoringSingle}>
                  {scoringSingle ? "Scoring..." : "Score Transaction"}
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  onClick={() =>
                    setFormFeatures({ step: "140", type: "PAYMENT", amount: "450", oldbalanceOrg: "22000", oldbalanceDest: "0" })
                  }
                >
                  Legitimate Preset
                </Button>
              </div>
            </form>
          </Card>

          <Card className="lg:col-span-7">
            <CardHeader title="Decision Engine Output & Risk Drivers" />
            {singleResult ? (
              <div className="space-y-4 p-4">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <KpiCard label="Fraud Probability" value={`${singleResult.decision.fraud_probability_pct}%`} tone="blue" />
                  <KpiCard label="Risk Level" value={singleResult.decision.risk_level} tone={singleResult.decision.risk_level === "HIGH" ? "red" : singleResult.decision.risk_level === "MEDIUM" ? "amber" : "green"} />
                  <KpiCard label="Recommended Action" value={singleResult.decision.recommended_action} />
                  <KpiCard label="Est. Exposure" value={`$${Number(singleResult.decision.estimated_exposure).toLocaleString()}`} tone="red" />
                </div>
                <Banner tone="info" message={singleResult.decision.explanation} />
                <div className="space-y-1.5 text-xs">
                  <div className="font-semibold text-slate-200">
                    Contributing Drivers ({singleResult.explanation.method_label})
                  </div>
                  {(singleResult.explanation.human_reasons || []).map((r: string, idx: number) => (
                    <div key={idx} className="text-slate-300">• {r}</div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="p-8 text-center text-xs text-slate-500">
                Submit a transaction on the left to compute live model inference and SHAP attribution.
              </div>
            )}
          </Card>
        </div>
      )}

      {tab === "bulk" && (
        <Card>
          <CardHeader
            title="Unlabeled Dataset Batch Scoring"
            subtitle={`Validates exact schema compatibility with ${activeModel?.algorithm} ${activeModel?.version} before scoring`}
          />
          <div className="space-y-4 p-4">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-[#090f1d] py-8 text-xs text-slate-300 hover:border-slate-500">
              <Upload className="h-7 w-7 text-blue-400" />
              <span className="mt-2 font-medium">
                {scoringBulk ? "Validating schema & scoring batch..." : "Upload CSV / XLSX / Parquet batch for scoring"}
              </span>
              <span className="mt-1 text-slate-500">
                Required features: {activeModel?.feature_schema?.raw_input_columns?.join(", ")}
              </span>
              <input
                type="file"
                accept=".csv,.xlsx,.parquet"
                className="hidden"
                onChange={(e) => handleBulkFile(e.target.files?.[0])}
              />
            </label>

            {bulkResult && (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <KpiCard label="Rows Scored" value={bulkResult.rows_scored.toLocaleString()} tone="blue" />
                  <KpiCard label="High Risk" value={String(bulkResult.risk_counts.HIGH)} tone="red" />
                  <KpiCard label="Medium Risk" value={String(bulkResult.risk_counts.MEDIUM)} tone="amber" />
                  <KpiCard label="Total Exposure" value={`$${Number(bulkResult.total_exposure).toLocaleString()}`} />
                </div>
                <Button
                  onClick={() => {
                    const blob = new Blob([bulkResult.csv_content], { type: "text/csv;charset=utf-8;" });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement("a");
                    a.href = url;
                    a.download = "finsight_scored_batch.csv";
                    a.click();
                    URL.revokeObjectURL(url);
                  }}
                >
                  <Download className="h-3.5 w-3.5" /> Download Scored CSV
                </Button>
              </div>
            )}
          </div>
        </Card>
      )}

      {tab === "threshold" && (
        <Card>
          <CardHeader
            title="Cost-Sensitive Decision Threshold Optimization"
            subtitle="Separates ML probability estimation from business cost optimization using validation probabilities"
            action={<Button onClick={handleRunThresholdAnalysis}>Compute Optimal Threshold</Button>}
          />
          <div className="space-y-4 p-4">
            {thresholdAnalysis ? (
              <>
                <Banner
                  tone="success"
                  title="Recommended Operating Threshold"
                  message={`Decline threshold >= ${(thresholdAnalysis.recommended_threshold * 100).toFixed(0)}% minimizes total estimated cost ($${Number(thresholdAnalysis.recommended_summary?.total_cost || 0).toLocaleString()}) given FP=$${policy.fpCost}, Review=$${policy.investigationCost}, and FN=$${policy.fnCost}.`}
                />
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={thresholdAnalysis.curve}>
                      <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                      <XAxis dataKey="threshold" stroke="#64748b" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0c1322", border: "1px solid #1e293b", fontSize: "12px" }} />
                      <Line type="monotone" dataKey="total_cost" name="Total Business Cost ($)" stroke="#ef4444" strokeWidth={2} />
                      <Line type="monotone" dataKey="operational_cost" name="Review/FP Cost ($)" stroke="#38bdf8" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </>
            ) : (
              <p className="text-xs text-slate-400">
                Click <strong>Compute Optimal Threshold</strong> to simulate Approve / Manual Review / Decline volume and business cost across thresholds 10%–95%. Configure cost assumptions in Settings.
              </p>
            )}
          </div>
        </Card>
      )}
    </div>
  );
}
