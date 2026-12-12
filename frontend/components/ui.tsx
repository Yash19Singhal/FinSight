"use client";

import React from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { AlertCircle, CheckCircle2, Info } from "lucide-react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Card({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "rounded-lg border border-slate-800/90 bg-[#0c1322] shadow-sm transition-colors",
        className
      )}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-3">
      <div>
        <h3 className="text-sm font-semibold tracking-tight text-slate-100">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
      </div>
      {action && <div>{action}</div>}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  subtext,
  tone = "default",
  icon,
}: {
  label: string;
  value: string;
  subtext?: string;
  tone?: "default" | "blue" | "green" | "amber" | "red";
  icon?: React.ReactNode;
}) {
  const toneColor = {
    default: "text-slate-100",
    blue: "text-sky-400",
    green: "text-emerald-400",
    amber: "text-amber-400",
    red: "text-rose-400",
  }[tone];

  return (
    <Card className="p-4 hover:border-slate-700/90">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {icon && <span className="text-slate-500">{icon}</span>}
      </div>
      <div className={cn("mt-2 text-2xl font-semibold tabular-nums tracking-tight", toneColor)}>
        {value}
      </div>
      {subtext && <p className="mt-1 truncate text-xs text-slate-400">{subtext}</p>}
    </Card>
  );
}

export function Badge({
  children,
  variant = "neutral",
}: {
  children: React.ReactNode;
  variant?: "neutral" | "blue" | "green" | "amber" | "red";
}) {
  const cls = {
    neutral: "border-slate-700 bg-slate-800/70 text-slate-300",
    blue: "border-blue-500/30 bg-blue-500/10 text-blue-300",
    green: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    amber: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    red: "border-rose-500/30 bg-rose-500/10 text-rose-300",
  }[variant];

  return (
    <span
      className={cn(
        "inline-flex items-center rounded border px-2 py-0.5 text-[11px] font-medium tracking-wide",
        cls
      )}
    >
      {children}
    </span>
  );
}

export function RiskPill({ level }: { level: string }) {
  const v = level === "HIGH" ? "red" : level === "MEDIUM" ? "amber" : "green";
  return <Badge variant={v}>{level}</Badge>;
}

export function ActionPill({ action }: { action: string }) {
  const v =
    action === "DECLINE"
      ? "red"
      : action === "APPROVE"
      ? "green"
      : action.includes("REVIEW")
      ? "amber"
      : "blue";
  return <Badge variant={v}>{action}</Badge>;
}

export function Button({
  children,
  variant = "primary",
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
}) {
  const vCls = {
    primary: "bg-blue-600 text-white hover:bg-blue-500 border-transparent",
    secondary: "bg-[#111b2e] text-slate-200 border-slate-700 hover:bg-slate-800",
    ghost: "bg-transparent text-slate-300 border-transparent hover:bg-slate-800/70",
    danger: "bg-rose-600/20 text-rose-300 border-rose-500/40 hover:bg-rose-600/30",
  }[variant];

  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-md border px-3.5 py-2 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
        vCls,
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function Banner({
  tone = "info",
  title,
  message,
}: {
  tone?: "info" | "error" | "success";
  title?: string;
  message: string;
}) {
  const cfg = {
    info: {
      box: "border-blue-500/30 bg-blue-500/10 text-blue-200",
      Icon: Info,
    },
    error: {
      box: "border-rose-500/30 bg-rose-500/10 text-rose-200",
      Icon: AlertCircle,
    },
    success: {
      box: "border-emerald-500/30 bg-emerald-500/10 text-emerald-200",
      Icon: CheckCircle2,
    },
  }[tone];
  const Icon = cfg.Icon;
  return (
    <div className={cn("flex items-start gap-2.5 rounded-md border px-3.5 py-2.5 text-xs", cfg.box)}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div>
        {title && <span className="mr-1.5 font-semibold">{title}:</span>}
        <span>{message}</span>
      </div>
    </div>
  );
}
