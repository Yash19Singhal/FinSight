"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, ArrowRight, Clock, Cpu, DollarSign, ShieldAlert, TrendingUp } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { ActionPill, Badge, Banner, Card, CardHeader, KpiCard, RiskPill } from "@/components/ui";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c1322",
  border: "1px solid #1e293b",
  borderRadius: "6px",
  fontSize: "12px",
  color: "#f1f5f9",
};

export default function OverviewPage() {
  const { activeWorkspaceId } = useWorkspace();
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [bucketRange, setBucketRange] = useState<"ALL" | "LAST_50">("ALL");

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .overview(activeWorkspaceId)
      .then((res) => {
        if (active) {
          setData(res);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load overview");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [activeWorkspaceId]);

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-6">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="h-24 animate-pulse rounded-lg border border-slate-800 bg-[#0c1322]" />
          ))}
        </div>
        <div className="h-72 animate-pulse rounded-lg border border-slate-800 bg-[#0c1322]" />
      </div>
    );
  }

  if (error || !data) {
    return <Banner tone="error" title="Overview Error" message={error || "Unable to fetch dashboard metrics."} />;
  }

  const kpis = data.kpis;
  const rawSeries: any[] = data.charts?.time_series || [];
  const timeSeries = bucketRange === "LAST_50" ? rawSeries.slice(-Math.max(1, Math.floor(rawSeries.length / 2))) : rawSeries;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Executive Risk Intelligence
          </h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Live portfolio telemetry, model evaluation metrics, and flagged transaction oversight.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Time Horizon:</span>
          <select
            value={bucketRange}
            onChange={(e) => setBucketRange(e.target.value as "ALL" | "LAST_50")}
            className="rounded border border-slate-700 bg-[#0c1322] px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="ALL">Full Dataset Window</option>
            <option value="LAST_50">Recent Half Window</option>
          </select>
        </div>
      </div>

      {kpis.is_synthetic_demo && (
        <Banner
          tone="info"
          title="Synthetic Demo Mode"
          message="Active baseline uses PaySim-compatible synthetic transaction data for demonstration—not real banking fraud performance."
        />
      )}

      {/* Top 6 Executive KPIs */}
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        <KpiCard
          label="Transactions Analyzed"
          value={Number(kpis.transactions_analyzed || 0).toLocaleString()}
          subtext={data.active_dataset?.name || "Active dataset"}
          tone="blue"
          icon={<Activity className="h-4 w-4" />}
        />
        <KpiCard
          label="Fraud Detection Rate"
          value={`${Number(kpis.fraud_detection_rate || 0).toFixed(1)}%`}
          subtext="Held-out model recall"
          tone="green"
          icon={<TrendingUp className="h-4 w-4" />}
        />
        <KpiCard
          label="High-Risk Exposure"
          value={`$${Number(kpis.high_risk_exposure || 0).toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
          subtext="Risk-weighted (>=70%)"
          tone="red"
          icon={<DollarSign className="h-4 w-4" />}
        />
        <KpiCard
          label="Active Model"
          value={kpis.active_model_label || "None"}
          subtext={`PR-AUC: ${data.active_model?.metrics?.pr_auc ?? "N/A"}`}
          tone="default"
          icon={<Cpu className="h-4 w-4" />}
        />
        <KpiCard
          label="Avg Prediction Latency"
          value={`${Number(kpis.average_latency_ms || 0).toFixed(2)} ms`}
          subtext="End-to-end scoring"
          tone="blue"
          icon={<Clock className="h-4 w-4" />}
        />
        <KpiCard
          label="Data Drift Status"
          value={kpis.data_drift_status || "Stable"}
          subtext="PSI feature check"
          tone={kpis.data_drift_status === "Significant Drift" ? "red" : kpis.data_drift_status === "Moderate Shift" ? "amber" : "green"}
          icon={<ShieldAlert className="h-4 w-4" />}
        />
      </div>

      {/* Primary Charts Row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader
            title="Transaction Volume Over Time"
            subtitle="Total transaction cadence vs. positive fraud occurrences"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timeSeries}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="bucket" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Area type="monotone" dataKey="total" name="Total Tx" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.16} />
                <Area type="monotone" dataKey="fraud" name="Fraud Tx" stroke="#ef4444" fill="#ef4444" fillOpacity={0.35} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader
            title="Risk Score Distribution"
            subtitle="Held-out model probability density across 10% buckets"
          />
          <div className="h-72 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.charts?.risk_distribution || []}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="bucket" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Transactions" radius={[3, 3, 0, 0]}>
                  {(data.charts?.risk_distribution || []).map((_: any, idx: number) => (
                    <Cell
                      key={idx}
                      fill={idx >= 7 ? "#ef4444" : idx >= 2 ? "#f59e0b" : "#10b981"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Secondary Charts Row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card>
          <CardHeader title="Fraud vs. Legitimate Split" subtitle="Class distribution in active dataset" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={data.charts?.target_distribution || []}
                  dataKey="count"
                  nameKey="label"
                  innerRadius={52}
                  outerRadius={82}
                  paddingAngle={3}
                >
                  {(data.charts?.target_distribution || []).map((entry: any, i: number) => (
                    <Cell key={i} fill={entry.label === "1" ? "#ef4444" : "#10b981"} />
                  ))}
                </Pie>
                <Tooltip contentStyle={TOOLTIP_STYLE} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="Transaction Type Breakdown" subtitle="Volume & fraud rate by payment channel" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.charts?.category_breakdown || []}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="category" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Total" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="positive_count" name="Fraud" fill="#ef4444" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="Model Performance Trend" subtitle="PR-AUC & ROC-AUC across experiments" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.charts?.model_performance_trend || []}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 9 }} />
                <YAxis domain={[0, 1]} stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Line type="monotone" dataKey="pr_auc" name="PR-AUC" stroke="#38bdf8" strokeWidth={2} />
                <Line type="monotone" dataKey="roc_auc" name="ROC-AUC" stroke="#3b82f6" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Tables Row */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-7">
          <CardHeader
            title="Recent High-Risk & Flagged Transactions"
            subtitle="Scored live and persisted in investigation queue"
            action={
              <Link href="/transactions" className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300">
                Investigate Queue <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Ref</th>
                  <th className="px-4 py-2.5">Type</th>
                  <th className="px-4 py-2.5 text-right">Amount</th>
                  <th className="px-4 py-2.5 text-right">Prob</th>
                  <th className="px-4 py-2.5">Risk</th>
                  <th className="px-4 py-2.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(data.recent_suspicious_transactions || []).map((tx: any) => (
                  <tr key={tx.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2.5 font-mono text-slate-200">{tx.transaction_ref}</td>
                    <td className="px-4 py-2.5 text-slate-300">{tx.tx_type}</td>
                    <td className="px-4 py-2.5 text-right tabular-nums text-slate-200">
                      ${Number(tx.amount).toLocaleString(undefined, { minimumFractionDigits: 2 })}
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums font-medium text-slate-100">
                      {(Number(tx.fraud_probability) * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5"><RiskPill level={tx.risk_level} /></td>
                    <td className="px-4 py-2.5"><ActionPill action={tx.recommended_action} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="xl:col-span-5">
          <CardHeader
            title="Recent Experiments & Analyst Activity"
            action={
              <Link href="/experiments" className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300">
                All Experiments <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            }
          />
          <div className="divide-y divide-slate-800/70">
            {(data.recent_experiments || []).slice(0, 4).map((exp: any) => (
              <div key={exp.id} className="flex items-center justify-between px-4 py-2.5 text-xs">
                <div>
                  <div className="font-medium text-slate-200">{exp.model_name}</div>
                  <div className="text-[11px] text-slate-500">
                    {exp.task_type} • {exp.training_duration_sec}s
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="blue">
                    {exp.metrics?.pr_auc !== undefined
                      ? `PR-AUC ${exp.metrics.pr_auc}`
                      : exp.metrics?.r2 !== undefined
                      ? `R2 ${exp.metrics.r2}`
                      : `F1 ${exp.metrics?.f1_score ?? "N/A"}`}
                  </Badge>
                  {exp.is_selected && <Badge variant="green">Best</Badge>}
                </div>
              </div>
            ))}
            {(data.recent_analyst_actions || []).slice(0, 3).map((aud: any) => (
              <div key={aud.id} className="flex items-center justify-between px-4 py-2 text-[11px] text-slate-400">
                <span>
                  <strong className="text-slate-300">{aud.actor}</strong> • {aud.action_type}
                </span>
                <span className="font-mono text-slate-500">{aud.entity_id.slice(0, 12)}</span>
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
