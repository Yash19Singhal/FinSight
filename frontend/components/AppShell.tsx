"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Bell,
  Box,
  Cpu,
  Database,
  FileSearch,
  FlaskConical,
  LayoutDashboard,
  Menu,
  SearchCheck,
  Settings,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";
import { useWorkspace } from "./WorkspaceContext";
import { Badge, cn } from "./ui";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/datasets", label: "Datasets", icon: Database },
  { href: "/explorer", label: "Data Explorer", icon: BarChart3 },
  { href: "/workbench", label: "ML Workbench", icon: Cpu },
  { href: "/experiments", label: "Experiments", icon: FlaskConical },
  { href: "/transactions", label: "Transaction Intelligence", icon: SearchCheck },
  { href: "/explainability", label: "Explainability", icon: Sparkles },
  { href: "/registry", label: "Model Registry", icon: Box },
  { href: "/monitoring", label: "Monitoring", icon: Activity },
  { href: "/audit-logs", label: "Audit Logs", icon: FileSearch },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const {
    workspaces,
    activeWorkspaceId,
    setActiveWorkspaceId,
    activeDataset,
    activeModel,
    driftStatus,
  } = useWorkspace();

  const driftVariant =
    driftStatus === "Significant Drift"
      ? "red"
      : driftStatus === "Moderate Shift"
      ? "amber"
      : "green";

  const SidebarContent = (
    <div className="flex h-full flex-col justify-between">
      <div>
        <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3.5">
          <Link href="/" className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-md border border-blue-500/40 bg-blue-500/15 text-blue-400">
              <ShieldAlert className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-slate-100">FinSight</div>
              <div className="text-[10px] font-medium uppercase tracking-widest text-slate-500">
                Risk Platform 2.0
              </div>
            </div>
          </Link>
          <button
            className="rounded p-1 text-slate-400 hover:bg-slate-800 lg:hidden"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="space-y-0.5 px-2.5 py-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/" ? pathname === "/" : pathname?.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={cn(
                  "flex items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors",
                  active
                    ? "bg-blue-600/15 text-blue-300 border border-blue-500/30"
                    : "text-slate-400 border border-transparent hover:bg-slate-800/60 hover:text-slate-200"
                )}
              >
                <Icon className={cn("h-4 w-4 shrink-0", active ? "text-blue-400" : "text-slate-500")} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-slate-800/80 p-3 text-[11px] text-slate-400">
        <div className="font-medium text-slate-300">Governance Guardrails</div>
        <p className="mt-1 leading-relaxed text-slate-500">
          Demo models use synthetic PaySim transactions. Not a certified banking fraud engine.
        </p>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#070b14] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 border-r border-slate-800/90 bg-[#090f1d] lg:block">
        <div className="sticky top-0 h-screen overflow-y-auto">{SidebarContent}</div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-64 border-r border-slate-800 bg-[#090f1d]">{SidebarContent}</div>
          <div
            className="flex-1 bg-black/60 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Contextual Top Header */}
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/90 bg-[#090f1d]/95 px-4 py-2.5 backdrop-blur-md lg:px-6">
          <div className="flex items-center gap-3">
            <button
              className="rounded-md border border-slate-800 p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>

            <div className="flex items-center gap-2">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                Workspace
              </span>
              <select
                value={activeWorkspaceId}
                onChange={(e) => setActiveWorkspaceId(e.target.value)}
                className="rounded border border-slate-700/80 bg-[#0c1322] px-2.5 py-1 text-xs font-medium text-slate-200 focus:border-blue-500 focus:outline-none"
                aria-label="Active workspace"
              >
                {workspaces.length > 0 ? (
                  workspaces.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.name}
                    </option>
                  ))
                ) : (
                  <option value="ws_default">Enterprise Fraud Ops</option>
                )}
              </select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="neutral">
              Dataset: {activeDataset ? activeDataset.name : "None"}
            </Badge>
            <Badge variant="blue">
              Model: {activeModel ? `${activeModel.algorithm} ${activeModel.version}` : "None"}
            </Badge>
            <Badge variant={driftVariant}>
              <Bell className="mr-1 h-3 w-3" />
              Drift: {driftStatus}
            </Badge>
            <div className="hidden items-center gap-2 border-l border-slate-800 pl-3 sm:flex">
              <div className="flex h-6 w-6 items-center justify-center rounded-full border border-slate-700 bg-slate-800 text-[10px] font-semibold text-slate-200">
                RA
              </div>
              <span className="text-xs text-slate-300">Risk Analyst</span>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
}
