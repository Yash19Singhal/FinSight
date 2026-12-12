"use client";

import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CheckCircle2, Cpu, Play, Sliders } from "lucide-react";
import { api } from "@/lib/api";
import { useWorkspace } from "@/components/WorkspaceContext";
import { Badge, Banner, Button, Card, CardHeader, KpiCard } from "@/components/ui";
import type { ExperimentRun } from "@/lib/types";

const TOOLTIP_STYLE = {
  backgroundColor: "#0c1322",
  border: "1px solid #1e293b",
  borderRadius: "6px",
  fontSize: "12px",
  color: "#f1f5f9",
};

export default function WorkbenchPage() {
  const {
    activeWorkspaceId,
    datasets,
    activeDataset,
    selectedDatasetId,
    setSelectedDatasetId,
    refreshWorkspace,
  } = useWorkspace();

  const [options, setOptions] = useState<any>(null);
  const [taskType, setTaskType] = useState<string>("binary_classification");
  const [targetCol, setTargetCol] = useState<string>("isFraud");
  const [excludedCols, setExcludedCols] = useState<string[]>([]);
  const [splitMode, setSplitMode] = useState<string>("chronological");
  const [timeCol, setTimeCol] = useState<string>("step");
  const [testSize, setTestSize] = useState<number>(0.2);

  const [numericScaler, setNumericScaler] = useState<string>("standard");
  const [categoricalEncoder, setCategoricalEncoder] = useState<string>("onehot");
  const [featureSelection, setFeatureSelection] = useState<string>("none");
  const [clipOutliers, setClipOutliers] = useState<boolean>(false);
  const [applyFE, setApplyFE] = useState<boolean>(true);
  const [useSmote, setUseSmote] = useState<boolean>(false);
  const [calibration, setCalibration] = useState<string>("none");
  const [tuningMode, setTuningMode] = useState<string>("none");
  const [runCv, setRunCv] = useState<boolean>(true);

  const [selectedModels, setSelectedModels] = useState<string[]>(["Logistic Regression", "Random Forest"]);
  const [training, setTraining] = useState<boolean>(false);
  const [trainingStage, setTrainingStage] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<{
    experiments: ExperimentRun[];
    best_model_name: string | null;
  } | null>(null);
  const [inspectedExp, setInspectedExp] = useState<ExperimentRun | null>(null);

  useEffect(() => {
    api.workbenchOptions().then(setOptions).catch(() => null);
  }, []);

  useEffect(() => {
    if (!activeDataset) return;
    const wiz = activeDataset.wizard_config;
    setTaskType(wiz.task_type || "binary_classification");
    setTargetCol(wiz.target_col || "");
    setExcludedCols([...(wiz.identifier_cols || []), ...(wiz.excluded_cols || [])]);
    setSplitMode(wiz.split_mode || "chronological");
    setTimeCol(wiz.time_col || "");
    setTestSize(wiz.test_size || 0.2);
  }, [activeDataset]);

  useEffect(() => {
    if (!options?.models_by_task) return;
    const avail: string[] = options.models_by_task[taskType] || [];
    setSelectedModels(avail.slice(0, 3));
  }, [taskType, options]);

  const allCols = activeDataset?.schema_report?.column_profiles.map((c) => c.name) || [];
  const availableModels: string[] = options?.models_by_task?.[taskType] || [];

  const handleTrain = async () => {
    if (!activeDataset) return;
    if (selectedModels.length === 0) {
      setError("Select at least one model to train.");
      return;
    }
    setTraining(true);
    setError(null);
    setTrainingStage("Fitting preprocessing pipelines and training selected models on server...");
    try {
      const res = await api.trainModels({
        workspace_id: activeWorkspaceId,
        dataset_id: activeDataset.id,
        task_type: taskType,
        target_col: targetCol || null,
        identifier_cols: activeDataset.wizard_config?.identifier_cols || [],
        excluded_cols: excludedCols,
        datetime_cols: activeDataset.wizard_config?.datetime_cols || [],
        split_mode: splitMode,
        time_col: timeCol || null,
        test_size: testSize,
        model_names: selectedModels,
        numeric_scaler: numericScaler,
        categorical_encoder: categoricalEncoder,
        feature_selection: featureSelection,
        clip_outliers: clipOutliers,
        apply_feature_engineering: applyFE,
        use_smote: useSmote,
        calibration_method: calibration,
        tuning_mode: tuningMode,
        run_cv: runCv,
        auto_register_best: true,
      });
      setRunResult(res);
      setInspectedExp(res.experiments[0] || null);
      setTrainingStage("");
      await refreshWorkspace();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Training failed");
      setTrainingStage("");
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-100">
            Advanced ML Workbench
          </h1>
          <p className="mt-0.5 text-xs text-slate-400">
            Configure task, preprocessing, feature selection, imbalance handling, calibration, hyperparameter tuning, and register top models.
          </p>
        </div>
        <Button onClick={handleTrain} disabled={training || !activeDataset}>
          <Play className="h-3.5 w-3.5" />
          {training ? "Training in Progress..." : "Train & Register Best Model"}
        </Button>
      </div>

      {trainingStage && <Banner tone="info" title="Pipeline Active" message={trainingStage} />}
      {error && <Banner tone="error" title="Workbench Error" message={error} />}

      {/* Configuration Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="lg:col-span-4">
          <CardHeader title="1–3. Dataset, Task & Target" subtitle="Step 1–3 of ML workflow" />
          <div className="space-y-3 p-4 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Dataset</label>
              <select
                value={selectedDatasetId || ""}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.rows.toLocaleString()} rows)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Prediction Task</label>
              <select
                value={taskType}
                onChange={(e) => setTaskType(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              >
                <option value="binary_classification">Binary Classification</option>
                <option value="multiclass_classification">Multiclass Classification</option>
                <option value="regression">Regression</option>
                <option value="anomaly_detection">Anomaly Detection</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Target Column</label>
              <select
                value={targetCol}
                onChange={(e) => setTargetCol(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              >
                <option value="">-- Unlabeled --</option>
                {allCols.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Split Strategy ({(testSize * 100).toFixed(0)}% test)</label>
              <div className="grid grid-cols-2 gap-2">
                <select
                  value={splitMode}
                  onChange={(e) => setSplitMode(e.target.value)}
                  className="rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="chronological">Chronological</option>
                  <option value="stratified">Stratified</option>
                  <option value="random">Random</option>
                </select>
                <select
                  value={timeCol}
                  onChange={(e) => setTimeCol(e.target.value)}
                  className="rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="">No time col</option>
                  {allCols.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-4">
          <CardHeader title="4. Preprocessing & Feature Selection" subtitle="Fitted strictly on training data" />
          <div className="space-y-3 p-4 text-xs">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-slate-400">Numeric Scaler</label>
                <select
                  value={numericScaler}
                  onChange={(e) => setNumericScaler(e.target.value)}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="standard">StandardScaler</option>
                  <option value="robust">RobustScaler</option>
                  <option value="none">None</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Categorical Encoding</label>
                <select
                  value={categoricalEncoder}
                  onChange={(e) => setCategoricalEncoder(e.target.value)}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="onehot">One-Hot (Safe Unknown)</option>
                  <option value="ordinal">Ordinal (Unknown = -1)</option>
                </select>
              </div>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Feature Selection</label>
              <select
                value={featureSelection}
                onChange={(e) => setFeatureSelection(e.target.value)}
                className="w-full rounded border border-slate-700 bg-[#090f1d] px-2.5 py-1.5 text-slate-200"
              >
                <option value="none">All Engineered Features</option>
                <option value="correlation">Correlation Top-K</option>
                <option value="mutual_info">Mutual Information</option>
                <option value="model_importance">Model Importance (RF)</option>
              </select>
            </div>
            <div className="space-y-1.5 pt-1">
              <label className="flex items-center gap-2 text-slate-300">
                <input type="checkbox" checked={applyFE} onChange={(e) => setApplyFE(e.target.checked)} />
                Decision-Time Feature Engineering
              </label>
              <label className="flex items-center gap-2 text-slate-300">
                <input type="checkbox" checked={clipOutliers} onChange={(e) => setClipOutliers(e.target.checked)} />
                IQR Outlier Clipping (Train Bounds)
              </label>
              <label className="flex items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={useSmote}
                  onChange={(e) => setUseSmote(e.target.checked)}
                  disabled={taskType === "regression" || taskType === "anomaly_detection"}
                />
                SMOTE Oversampling (Training Fold Only)
              </label>
            </div>
          </div>
        </Card>

        <Card className="lg:col-span-4">
          <CardHeader title="5–6. Models, Tuning & Calibration" subtitle="Select estimators & validation options" />
          <div className="space-y-3 p-4 text-xs">
            <div>
              <label className="mb-1.5 block text-slate-400">Model Laboratory</label>
              <div className="flex flex-wrap gap-1.5">
                {availableModels.map((m) => {
                  const active = selectedModels.includes(m);
                  return (
                    <button
                      key={m}
                      onClick={() =>
                        setSelectedModels((prev) =>
                          prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]
                        )
                      }
                      className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                        active
                          ? "border-blue-500 bg-blue-600/20 text-blue-200"
                          : "border-slate-800 bg-[#090f1d] text-slate-400"
                      }`}
                    >
                      {m}
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-slate-400">Probability Calibration</label>
                <select
                  value={calibration}
                  onChange={(e) => setCalibration(e.target.value)}
                  disabled={taskType !== "binary_classification"}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="none">None (Raw Scores)</option>
                  <option value="platt">Platt Scaling (Sigmoid)</option>
                  <option value="isotonic">Isotonic Regression</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Hyperparameter Search</label>
                <select
                  value={tuningMode}
                  onChange={(e) => setTuningMode(e.target.value)}
                  disabled={taskType === "anomaly_detection"}
                  className="w-full rounded border border-slate-700 bg-[#090f1d] px-2 py-1.5 text-slate-200"
                >
                  <option value="none">Default Baseline</option>
                  <option value="random">RandomizedSearchCV</option>
                  <option value="grid">GridSearchCV</option>
                </select>
              </div>
            </div>
            <label className="flex items-center gap-2 text-slate-300">
              <input type="checkbox" checked={runCv} onChange={(e) => setRunCv(e.target.checked)} />
              Compute 3-Fold Training Cross-Validation
            </label>
          </div>
        </Card>
      </div>

      {/* Results & Evaluation */}
      {runResult && (
        <div className="space-y-4">
          <Banner
            tone="success"
            title="Training Complete"
            message={`Completed ${runResult.experiments.length} experiment(s). Best model '${runResult.best_model_name}' promoted to Active in Model Registry.`}
          />

          <Card>
            <CardHeader title="Run Comparison" subtitle="Click any model row to inspect curves, calibration, and confusion matrix" />
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">Model</th>
                    <th className="px-4 py-2.5">Split</th>
                    <th className="px-4 py-2.5 text-right">Primary Metrics</th>
                    <th className="px-4 py-2.5 text-right">CV Mean</th>
                    <th className="px-4 py-2.5 text-right">Duration</th>
                    <th className="px-4 py-2.5">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {runResult.experiments.map((exp) => (
                    <tr
                      key={exp.id}
                      onClick={() => setInspectedExp(exp)}
                      className={`cursor-pointer transition-colors ${
                        inspectedExp?.id === exp.id ? "bg-blue-600/15" : "hover:bg-slate-800/40"
                      }`}
                    >
                      <td className="px-4 py-2.5 font-medium text-slate-100">{exp.model_name}</td>
                      <td className="px-4 py-2.5 text-slate-400">{exp.split_strategy}</td>
                      <td className="px-4 py-2.5 text-right font-mono text-slate-200">
                        {exp.task_type === "regression"
                          ? `RMSE ${exp.metrics.rmse} | R2 ${exp.metrics.r2}`
                          : exp.task_type === "anomaly_detection"
                          ? `Anomalies ${exp.metrics.anomaly_count} (${(exp.metrics.anomaly_rate * 100).toFixed(1)}%)`
                          : `PR-AUC ${exp.metrics.pr_auc ?? "N/A"} | Prec ${exp.metrics.precision} | Rec ${exp.metrics.recall}`}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-300">
                        {exp.cv_summary ? `${exp.cv_summary.mean} ± ${exp.cv_summary.std}` : "—"}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-400">{exp.training_duration_sec}s</td>
                      <td className="px-4 py-2.5">
                        {exp.is_selected ? <Badge variant="green">Active ({exp.model_version})</Badge> : <Badge>Evaluated</Badge>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {inspectedExp && (
            <div className="space-y-4">
              {inspectedExp.task_type === "binary_classification" && (
                <>
                  <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-5">
                    <KpiCard label="PR-AUC" value={String(inspectedExp.metrics.pr_auc)} tone="blue" />
                    <KpiCard label="Precision" value={`${(inspectedExp.metrics.precision * 100).toFixed(1)}%`} subtext={`FPR: ${(inspectedExp.metrics.false_positive_rate * 100).toFixed(2)}%`} tone="green" />
                    <KpiCard label="Recall" value={`${(inspectedExp.metrics.recall * 100).toFixed(1)}%`} subtext={`FNR: ${(inspectedExp.metrics.false_negative_rate * 100).toFixed(2)}%`} tone="amber" />
                    <KpiCard label="Brier Score" value={String(inspectedExp.metrics.brier_score)} subtext={inspectedExp.calibration_summary ? `${inspectedExp.calibration_summary.method} (${inspectedExp.calibration_summary.brier_before} → ${inspectedExp.calibration_summary.brier_after})` : "Uncalibrated"} />
                    <KpiCard label="Est. Business Cost" value={`$${Number(inspectedExp.metrics.estimated_business_cost).toLocaleString()}`} tone="red" />
                  </div>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                    <Card>
                      <CardHeader title="Precision-Recall Curve" />
                      <div className="h-60 p-3">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={inspectedExp.metrics.pr_curve || []}>
                            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                            <XAxis dataKey="recall" stroke="#64748b" tick={{ fontSize: 10 }} />
                            <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={[0, 1]} />
                            <Tooltip contentStyle={TOOLTIP_STYLE} />
                            <Line type="monotone" dataKey="precision" stroke="#38bdf8" dot={false} strokeWidth={2} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>

                    <Card>
                      <CardHeader title="ROC Curve" />
                      <div className="h-60 p-3">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={inspectedExp.metrics.roc_curve || []}>
                            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                            <XAxis dataKey="fpr" stroke="#64748b" tick={{ fontSize: 10 }} />
                            <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={[0, 1]} />
                            <Tooltip contentStyle={TOOLTIP_STYLE} />
                            <Line type="monotone" dataKey="tpr" stroke="#3b82f6" dot={false} strokeWidth={2} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>

                    <Card>
                      <CardHeader title="Calibration Curve" subtitle="Predicted prob vs. observed positive rate" />
                      <div className="h-60 p-3">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={inspectedExp.metrics.calibration_curve || []}>
                            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                            <XAxis dataKey="prob_pred" stroke="#64748b" tick={{ fontSize: 10 }} />
                            <YAxis stroke="#64748b" tick={{ fontSize: 10 }} domain={[0, 1]} />
                            <Tooltip contentStyle={TOOLTIP_STYLE} />
                            <Line type="monotone" dataKey="prob_true" stroke="#10b981" strokeWidth={2} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>
                  </div>
                </>
              )}

              {inspectedExp.task_type === "anomaly_detection" && (
                <Card>
                  <CardHeader title="Anomaly Score Distribution" subtitle="Normalized outlier score histogram" />
                  <div className="h-60 p-4">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={inspectedExp.metrics.score_distribution || []}>
                        <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                        <XAxis dataKey="bin" stroke="#64748b" tick={{ fontSize: 10 }} />
                        <YAxis stroke="#64748b" tick={{ fontSize: 10 }} />
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                        <Bar dataKey="count" fill="#f59e0b" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
              )}

              {inspectedExp.tuning_summary && (
                <Banner
                  tone="info"
                  title="Hyperparameter Tuning Summary"
                  message={`Mode: ${inspectedExp.tuning_summary.mode} | Baseline CV: ${inspectedExp.tuning_summary.baseline_cv_score} → Tuned CV: ${inspectedExp.tuning_summary.tuned_cv_score} | Best Params: ${JSON.stringify(inspectedExp.tuning_summary.best_params)}`}
                />
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
