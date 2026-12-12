import type { Metadata } from "next";
import "./globals.css";
import { WorkspaceProvider } from "@/components/WorkspaceContext";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "FinSight 2.0 — Enterprise Transaction Risk Intelligence",
  description:
    "Universal ML fraud detection, cost-sensitive decision intelligence, SHAP explainability, model registry, and drift monitoring.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b14] text-slate-100 antialiased">
        <WorkspaceProvider>
          <AppShell>{children}</AppShell>
        </WorkspaceProvider>
      </body>
    </html>
  );
}
