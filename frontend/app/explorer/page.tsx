"use client";

import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useWorkspace } from "@/components/WorkspaceContext";
import { api } from "@/lib/api";
import { Banner, Card, CardHeader } from "@/components/ui";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c1322",
  border: "1px solid #1e293b",
  borderRadius: "6px",
  fontSize: "12px",
  color: "#f1f5f9",
};

export default function DataExplorerPage() {
  const { activeDataset } = useWorkspace();
  const [eda, setEda] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!activeDataset) return;
    setLoading(true);
    api
      .datasetEda(activeDataset.id, activeDataset.wizard_config?.target_col)
      .then((res) => {
        setEda(res);
        setError(null);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to compute EDA"))
      .finally(() => setLoading(false));
  }, [activeDataset]);

  if (!activeDataset) {
    return <Banner tone="info" message="Upload or select a dataset in Datasets to explore distributions." />;
  }

  if (loading || !eda) {
    return <div className="h-80 animate-pulse rounded-lg border border-slate-800 bg-[#0c1322]" />;
  }

  if (error) {
    return <Banner tone="error" message={error} />;
  }

  const corrCols: string[] = eda.correlations?.columns || [];
  const corrMatrix: number[][] = eda.correlations?.matrix || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">
          Exploratory Data Analysis
        </h1>
        <p className="mt-0.5 text-xs text-slate-400">
          Distributions, missing-value diagnostics, channel risk patterns, and correlations for{" "}
          <span className="font-mono text-slate-200">{activeDataset.name}</span>.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader title="Target Class Distribution" subtitle={`Target: ${eda.target_col || "Unlabeled"}`} />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={eda.target_distribution || []} dataKey="count" nameKey="label" innerRadius={50} outerRadius={85}>
                  {(eda.target_distribution || []).map((e: any, idx: number) => (
                    <Cell key={idx} fill={e.label === "1" ? "#ef4444" : idx === 0 ? "#10b981" : "#3b82f6"} />
                  ))}
                </Pie>
                <Tooltip contentStyle={TOOLTIP_STYLE} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader
            title={`Numeric Distribution (${eda.numeric_hist_column || "Feature"})`}
            subtitle="Log-scaled histogram buckets for skewed monetary amounts"
          />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.numeric_histogram || []}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="bucket" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" fill="#38bdf8" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader
            title={`Category Breakdown (${eda.category_column || "N/A"})`}
            subtitle="Volume and positive target occurrences per category"
          />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.category_breakdown || []}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="category" stroke="#64748b" tick={{ fontSize: 10 }} />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Total" fill="#3b82f6" />
                <Bar dataKey="positive_count" name="Positive" fill="#ef4444" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card>
          <CardHeader title="Missing Value Analysis" subtitle="Missing percentage across columns" />
          <div className="h-64 p-4">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={eda.missing_summary || []} layout="vertical">
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} domain={[0, 100]} />
                <YAxis dataKey="column" type="category" width={110} stroke="#64748b" tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="missing_pct" name="Missing %" fill="#f59e0b" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      {/* Numeric Statistics & Correlation Matrix */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="lg:col-span-5">
          <CardHeader title="Numeric Feature Statistics" />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-3 py-2">Column</th>
                  <th className="px-3 py-2 text-right">Mean</th>
                  <th className="px-3 py-2 text-right">Median</th>
                  <th className="px-3 py-2 text-right">Max</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {(eda.numeric_stats || []).map((row: any) => (
                  <tr key={row.column}>
                    <td className="px-3 py-2 font-mono text-slate-200">{row.column}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-300">{row.mean.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-300">{row.median.toLocaleString()}</td>
                    <td className="px-3 py-2 text-right tabular-nums text-slate-300">{row.max.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="lg:col-span-7">
          <CardHeader title="Pearson Correlation Matrix" subtitle="Linear relationships across numeric attributes" />
          <div className="overflow-x-auto p-4">
            {corrCols.length >= 2 ? (
              <table className="w-full border-collapse text-[11px]">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left text-slate-400"></th>
                    {corrCols.map((c) => (
                      <th key={c} className="p-1.5 text-center font-mono text-slate-400">
                        {c.slice(0, 8)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {corrCols.map((rowName, i) => (
                    <tr key={rowName}>
                      <td className="p-1.5 font-mono text-slate-300">{rowName}</td>
                      {corrMatrix[i].map((val, j) => {
                        const abs = Math.abs(val);
                        const bg =
                          val >= 0
                            ? `rgba(59, 130, 246, ${0.12 + abs * 0.55})`
                            : `rgba(239, 68, 68, ${0.12 + abs * 0.55})`;
                        return (
                          <td
                            key={j}
                            style={{ backgroundColor: bg }}
                            className="border border-slate-900 p-1.5 text-center tabular-nums text-slate-100"
                          >
                            {val.toFixed(2)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="text-xs text-slate-400">Insufficient numeric columns for correlation heatmap.</p>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}
