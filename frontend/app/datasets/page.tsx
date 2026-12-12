"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Database, FileSpreadsheet, ShieldCheck, UploadCloud } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Button, Card, CardHeader, KpiCard } from "@/components/ui";
import type { WizardConfig } from "@/lib/types";

export default function DatasetsPage() {
  const {
    activeWorkspaceId,
    datasets,
    activeDataset,
    selectedDatasetId,
    setSelectedDatasetId,
    activeModel,
    refreshWorkspace,
  } = useWorkspace();

  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ tone: "info" | "error" | "success"; text: string } | null>(null);
  const [preview, setPreview] = useState<{ columns: string[]; rows: Record<string, any>[]; total_rows: number } | null>(null);
  const [wizardStep, setWizardStep] = useState<number>(1);
  const [wizard, setWizard] = useState<WizardConfig | null>(null);
  const [compatResult, setCompatResult] = useState<any>(null);

  useEffect(() => {
    if (activeDataset) {
      setWizard(activeDataset.wizard_config);
      api
        .previewDataset(activeDataset.id, 15, 0)
        .then(setPreview)
        .catch(() => setPreview(null));
    }
  }, [activeDataset]);

  const handleFileUpload = async (file: File | undefined | null) => {
    if (!file) return;
    setUploading(true);
    setStatusMsg(null);
    try {
      const ds = await api.uploadDataset(activeWorkspaceId, file);
      await refreshWorkspace();
      setSelectedDatasetId(ds.id);
      setStatusMsg({
        tone: "success",
        text: `Ingested ${ds.name} (${ds.rows.toLocaleString()} rows × ${ds.columns} columns, quality score ${ds.quality_score}/100).`,
      });
    } catch (err) {
      setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Upload failed" });
    } finally {
      setUploading(false);
    }
  };

  const handleCompatibilityUpload = async (file: File | undefined | null) => {
    if (!file) return;
    setStatusMsg(null);
    try {
      const res = await api.checkCompatibility(activeWorkspaceId, file, activeModel?.id);
      setCompatResult(res);
    } catch (err) {
      setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Compatibility check failed" });
    }
  };

  const handleSaveWizard = async () => {
    if (!activeDataset || !wizard) return;
    setStatusMsg(null);
    try {
      await api.saveWizardConfig(activeDataset.id, wizard);
      await refreshWorkspace();
      setStatusMsg({ tone: "success", text: "Dataset configuration wizard validated and saved." });
    } catch (err) {
      setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Validation failed" });
    }
  };

  const schema = activeDataset?.schema_report;
  const allCols = schema?.column_profiles.map((c) => c.name) || [];

  const toggleListItem = (field: "identifier_cols" | "excluded_cols" | "datetime_cols", col: string) => {
    if (!wizard) return;
    const current = wizard[field] || [];
    const next = current.includes(col) ? current.filter((c) => c !== col) : [...current, col];
    setWizard({ ...wizard, [field]: next });
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Universal Dataset Intelligence Workspace
          </h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Upload any CSV, Excel (.xlsx), or Parquet dataset, inspect automated schema detection, and run the 9-step configuration wizard.
          </p>
        </div>
        <Button
          variant="secondary"
          onClick={async () => {
            setUploading(true);
            try {
              const ds = await api.createDemoDataset(activeWorkspaceId, 12000);
              await refreshWorkspace();
              setSelectedDatasetId(ds.id);
              setStatusMsg({ tone: "success", text: "Generated fresh synthetic PaySim demo dataset." });
            } catch (err) {
              setStatusMsg({ tone: "error", text: err instanceof Error ? err.message : "Failed" });
            } finally {
              setUploading(false);
            }
          }}
          disabled={uploading}
        >
          <Database className="h-3.5 w-3.5" />
          New PaySim Demo Dataset
        </Button>
      </div>

      {statusMsg && <Banner tone={statusMsg.tone} message={statusMsg.text} />}

      {/* Upload Dropzone + Dataset Selector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader
            title="Dataset Upload Center"
            subtitle="Supports CSV, Excel (.xlsx), and Parquet up to 100 MB (files are parsed safely, never executed)"
          />
          <div className="p-4">
            <label
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                handleFileUpload(e.dataTransfer.files?.[0]);
              }}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${
                dragOver
                  ? "border-blue-400 bg-blue-500/10"
                  : "border-slate-700 bg-[#090f1d] hover:border-slate-500"
              }`}
            >
              <UploadCloud className="h-8 w-8 text-blue-400" />
              <p className="mt-2 text-sm font-medium text-slate-200">
                {uploading ? "Analyzing schema & ingesting dataset..." : "Drag and drop dataset or click to browse"}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                .csv, .xlsx, .parquet — automatic type, datetime, identifier, leakage & target inference
              </p>
              <input
                type="file"
                accept=".csv,.xlsx,.xls,.parquet"
                className="hidden"
                disabled={uploading}
                onChange={(e) => handleFileUpload(e.target.files?.[0])}
              />
            </label>
          </div>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader title="Workspace Datasets" subtitle="Select active dataset to inspect or configure" />
          <div className="max-h-56 divide-y divide-slate-800/70 overflow-y-auto">
            {datasets.map((ds) => (
              <button
                key={ds.id}
                onClick={() => setSelectedDatasetId(ds.id)}
                className={`flex w-full items-center justify-between px-4 py-2.5 text-left text-xs transition-colors ${
                  ds.id === activeDataset?.id ? "bg-blue-600/15 text-blue-200" : "hover:bg-slate-800/40 text-slate-300"
                }`}
              >
                <div>
                  <div className="font-medium">{ds.name}</div>
                  <div className="text-[11px] text-slate-500">
                    {ds.rows.toLocaleString()} rows • {ds.columns} cols • {ds.file_format.toUpperCase()}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {ds.is_synthetic_demo && <Badge variant="neutral">Synthetic</Badge>}
                  <Badge variant={ds.quality_score >= 85 ? "green" : "amber"}>
                    Q {ds.quality_score}
                  </Badge>
                </div>
              </button>
            ))}
          </div>
        </Card>
      </div>

      {/* Schema Detection Report */}
      {schema && activeDataset && (
        <>
          <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-6">
            <KpiCard label="Rows" value={schema.rows.toLocaleString()} subtext={`${(activeDataset.file_size_bytes / 1024).toFixed(1)} KB`} tone="blue" />
            <KpiCard label="Columns" value={String(schema.columns)} subtext={`${schema.numerical_columns.length} num / ${schema.categorical_columns.length} cat`} />
            <KpiCard label="Quality Score" value={`${schema.quality_score}/100`} subtext={`Missing: ${schema.missing_pct}%`} tone={schema.quality_score >= 85 ? "green" : "amber"} />
            <KpiCard label="Duplicates" value={`${schema.duplicate_pct}%`} subtext={`${schema.duplicate_count.toLocaleString()} rows`} />
            <KpiCard label="Recommended Task" value={schema.recommended_task.replace("_", " ")} subtext={`Target: ${schema.recommended_target || "None"}`} tone="blue" />
            <KpiCard label="Class Imbalance" value={schema.class_imbalance} subtext={`${schema.leakage_columns.length} leakage flagged`} tone="amber" />
          </div>

          {/* 9-Step Configuration Wizard */}
          {wizard && (
            <Card>
              <CardHeader
                title="9-Step Dataset Configuration Wizard"
                subtitle={`Step ${wizardStep} of 9 — Recommended defaults pre-populated from schema inference`}
                action={
                  <div className="flex items-center gap-2">
                    <Button variant="secondary" onClick={() => setWizardStep((s) => Math.max(1, s - 1))} disabled={wizardStep === 1}>
                      Previous
                    </Button>
                    {wizardStep < 9 ? (
                      <Button onClick={() => setWizardStep((s) => Math.min(9, s + 1))}>Next Step</Button>
                    ) : (
                      <Button onClick={handleSaveWizard}>
                        <CheckCircle2 className="h-3.5 w-3.5" /> Validate & Save
                      </Button>
                    )}
                  </div>
                }
              />
              <div className="p-4 space-y-4">
                <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-9">
                  {[
                    "1. Task",
                    "2. Target",
                    "3. IDs",
                    "4. Exclude",
                    "5. Dates",
                    "6. Ratio",
                    "7. Split",
                    "8. Review",
                    "9. Validate",
                  ].map((lbl, idx) => (
                    <button
                      key={lbl}
                      onClick={() => setWizardStep(idx + 1)}
                      className={`rounded px-2 py-1.5 text-[11px] font-medium transition-colors ${
                        wizardStep === idx + 1
                          ? "bg-blue-600 text-white"
                          : wizardStep > idx + 1
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                          : "bg-slate-900 text-slate-400 border border-slate-800"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                {wizardStep === 1 && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
                    {[
                      { id: "binary_classification", title: "Binary Classification", desc: "Fraud / Default (0 vs 1)" },
                      { id: "multiclass_classification", title: "Multiclass Classification", desc: "Risk tiers or categories" },
                      { id: "regression", title: "Regression", desc: "Continuous exposure / loss" },
                      { id: "anomaly_detection", title: "Anomaly Detection", desc: "Unlabeled outlier scoring" },
                    ].map((opt) => (
                      <button
                        key={opt.id}
                        onClick={() => setWizard({ ...wizard, task_type: opt.id as WizardConfig["task_type"] })}
                        className={`rounded-lg border p-3 text-left transition-colors ${
                          wizard.task_type === opt.id
                            ? "border-blue-500 bg-blue-500/15"
                            : "border-slate-800 bg-[#090f1d] hover:border-slate-700"
                        }`}
                      >
                        <div className="text-xs font-semibold text-slate-100">{opt.title}</div>
                        <div className="mt-1 text-[11px] text-slate-400">{opt.desc}</div>
                      </button>
                    ))}
                  </div>
                )}

                {wizardStep === 2 && (
                  <div className="max-w-md space-y-2">
                    <label className="block text-xs font-medium text-slate-300">
                      Target Column {wizard.task_type === "anomaly_detection" ? "(Optional ground-truth label)" : "(Required)"}
                    </label>
                    <select
                      value={wizard.target_col || ""}
                      onChange={(e) => setWizard({ ...wizard, target_col: e.target.value || null })}
                      className="w-full rounded border border-slate-700 bg-[#090f1d] px-3 py-2 text-xs text-slate-200"
                    >
                      <option value="">-- No Target / Unlabeled --</option>
                      {allCols.map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                  </div>
                )}

                {wizardStep === 3 && (
                  <div>
                    <p className="mb-2 text-xs text-slate-400">Select Identifier Columns (excluded from training to avoid memorization):</p>
                    <div className="flex flex-wrap gap-2">
                      {allCols.map((c) => (
                        <button
                          key={c}
                          onClick={() => toggleListItem("identifier_cols", c)}
                          className={`rounded border px-2.5 py-1 text-xs ${
                            wizard.identifier_cols.includes(c)
                              ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                              : "border-slate-800 bg-[#090f1d] text-slate-400"
                          }`}
                        >
                          {c}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {wizardStep === 4 && (
                  <div>
                    <p className="mb-2 text-xs text-slate-400">Select Columns to Exclude (e.g., post-transaction balances, rule flags, leakage):</p>
                    <div className="flex flex-wrap gap-2">
                      {allCols.map((c) => (
                        <button
                          key={c}
                          onClick={() => toggleListItem("excluded_cols", c)}
                          className={`rounded border px-2.5 py-1 text-xs ${
                            wizard.excluded_cols.includes(c)
                              ? "border-rose-500/50 bg-rose-500/15 text-rose-200"
                              : "border-slate-800 bg-[#090f1d] text-slate-400"
                          }`}
                        >
                          {c}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {wizardStep === 5 && (
                  <div>
                    <p className="mb-2 text-xs text-slate-400">Select Datetime / Timestamp Columns (expanded into hour/weekday features):</p>
                    <div className="flex flex-wrap gap-2">
                      {allCols.map((c) => (
                        <button
                          key={c}
                          onClick={() => toggleListItem("datetime_cols", c)}
                          className={`rounded border px-2.5 py-1 text-xs ${
                            wizard.datetime_cols.includes(c)
                              ? "border-blue-500/50 bg-blue-500/15 text-blue-200"
                              : "border-slate-800 bg-[#090f1d] text-slate-400"
                          }`}
                        >
                          {c}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {wizardStep === 6 && (
                  <div className="max-w-md space-y-2">
                    <label className="block text-xs font-medium text-slate-300">
                      Held-Out Test Split Ratio: {(wizard.test_size * 100).toFixed(0)}%
                    </label>
                    <input
                      type="range"
                      min={0.1}
                      max={0.4}
                      step={0.05}
                      value={wizard.test_size}
                      onChange={(e) => setWizard({ ...wizard, test_size: parseFloat(e.target.value) })}
                      className="w-full"
                    />
                  </div>
                )}

                {wizardStep === 7 && (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 max-w-2xl">
                    <div>
                      <label className="block text-xs font-medium text-slate-300 mb-1">Split Strategy</label>
                      <select
                        value={wizard.split_mode}
                        onChange={(e) => setWizard({ ...wizard, split_mode: e.target.value as WizardConfig["split_mode"] })}
                        className="w-full rounded border border-slate-700 bg-[#090f1d] px-3 py-2 text-xs text-slate-200"
                      >
                        <option value="chronological">Chronological (Ordered by Time)</option>
                        <option value="stratified">Stratified (Preserves Class Ratio)</option>
                        <option value="random">Random Split</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-300 mb-1">Time Column (for Chronological Split)</label>
                      <select
                        value={wizard.time_col || ""}
                        onChange={(e) => setWizard({ ...wizard, time_col: e.target.value || null })}
                        className="w-full rounded border border-slate-700 bg-[#090f1d] px-3 py-2 text-xs text-slate-200"
                      >
                        <option value="">-- None --</option>
                        {allCols.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    </div>
                  </div>
                )}

                {wizardStep === 8 && (
                  <div className="rounded-md border border-slate-800 bg-[#090f1d] p-3 text-xs space-y-1.5">
                    <div><strong>Task:</strong> {wizard.task_type} | <strong>Target:</strong> {wizard.target_col || "Unlabeled"}</div>
                    <div><strong>Split:</strong> {wizard.split_mode} ({(wizard.test_size * 100).toFixed(0)}% held-out)</div>
                    <div><strong>Identifiers Excluded:</strong> {wizard.identifier_cols.join(", ") || "None"}</div>
                    <div><strong>Leakage / Other Excluded:</strong> {wizard.excluded_cols.join(", ") || "None"}</div>
                    <div>
                      <strong>Modeling Features ({allCols.filter((c) => c !== wizard.target_col && !wizard.identifier_cols.includes(c) && !wizard.excluded_cols.includes(c)).length}):</strong>{" "}
                      {allCols.filter((c) => c !== wizard.target_col && !wizard.identifier_cols.includes(c) && !wizard.excluded_cols.includes(c)).join(", ")}
                    </div>
                  </div>
                )}

                {wizardStep === 9 && (
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs">
                    <span className="text-emerald-200">
                      Ready to validate schema rules and persist dataset configuration for ML Workbench training.
                    </span>
                    <div className="flex items-center gap-2">
                      <Button onClick={handleSaveWizard}>Save Configuration</Button>
                      <Link href="/workbench" className="inline-flex items-center gap-1 rounded-md border border-blue-500/40 bg-blue-600/20 px-3 py-2 text-xs font-medium text-blue-200 hover:bg-blue-600/30">
                        Open ML Workbench <ArrowRight className="h-3.5 w-3.5" />
                      </Link>
                    </div>
                  </div>
                )}
              </div>
            </Card>
          )}

          {/* Unlabeled Compatibility Checker + Column Profiles */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <Card className="lg:col-span-5">
              <CardHeader
                title="Unlabeled Dataset Compatibility Check"
                subtitle={`Verify if an unlabeled file satisfies ${activeModel ? `${activeModel.algorithm} ${activeModel.version}` : "active model"}`}
              />
              <div className="p-4 space-y-3">
                <label className="flex cursor-pointer items-center justify-center gap-2 rounded-md border border-dashed border-slate-700 bg-[#090f1d] px-4 py-3 text-xs text-slate-300 hover:border-slate-500">
                  <FileSpreadsheet className="h-4 w-4 text-blue-400" />
                  <span>Select unlabeled CSV/XLSX/Parquet to validate</span>
                  <input
                    type="file"
                    accept=".csv,.xlsx,.parquet"
                    className="hidden"
                    onChange={(e) => handleCompatibilityUpload(e.target.files?.[0])}
                  />
                </label>
                {compatResult && (
                  <div className="space-y-2 text-xs">
                    <Banner
                      tone={compatResult.is_compatible ? "success" : "error"}
                      message={compatResult.message}
                    />
                    {compatResult.missing_columns?.length > 0 && (
                      <div className="text-[11px] text-rose-300">
                        Missing: {compatResult.missing_columns.join(", ")}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </Card>

            <Card className="lg:col-span-7">
              <CardHeader title="Automated Schema & Leakage Report" subtitle="Column inference and data quality flags" />
              <div className="max-h-72 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-800 bg-[#0c1322] text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Column</th>
                      <th className="px-3 py-2">Inferred</th>
                      <th className="px-3 py-2 text-right">Missing %</th>
                      <th className="px-3 py-2 text-right">Unique</th>
                      <th className="px-3 py-2">Flags</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {schema.column_profiles.map((col) => (
                      <tr key={col.name} className="hover:bg-slate-800/30">
                        <td className="px-3 py-2 font-mono text-slate-200">{col.name}</td>
                        <td className="px-3 py-2 text-slate-400">{col.inferred_type}</td>
                        <td className="px-3 py-2 text-right tabular-nums">{col.missing_pct}%</td>
                        <td className="px-3 py-2 text-right tabular-nums">{col.unique_count.toLocaleString()}</td>
                        <td className="px-3 py-2 flex flex-wrap gap-1">
                          {col.is_identifier && <Badge variant="amber">ID</Badge>}
                          {col.is_potential_leakage && <Badge variant="red">Leakage</Badge>}
                          {col.is_constant && <Badge variant="neutral">Constant</Badge>}
                          {col.is_high_missing && <Badge variant="red">High Missing</Badge>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>

          {/* Preview */}
          {preview && (
            <Card>
              <CardHeader title="Dataset Preview" subtitle={`First ${preview.rows.length} rows of ${preview.total_rows.toLocaleString()}`} />
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <tr>
                      {preview.columns.map((c) => (
                        <th key={c} className="px-3 py-2 whitespace-nowrap">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {preview.rows.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-800/30">
                        {preview.columns.map((c) => (
                          <td key={c} className="px-3 py-1.5 whitespace-nowrap font-mono text-[11px] text-slate-300">
                            {row[c] === null || row[c] === undefined ? "—" : String(row[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
