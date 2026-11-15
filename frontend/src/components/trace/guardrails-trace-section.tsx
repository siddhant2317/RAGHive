"use client";

import React from "react";
import { GuardrailsTrace } from "@/lib/api/types";
import { ShieldCheck, ShieldAlert, ShieldOff, Cpu } from "lucide-react";
import { cn } from "@/lib/utils/cn";

interface Props {
  trace: GuardrailsTrace;
}

function Badge({ pass }: { pass: boolean }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide",
        pass
          ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
          : "bg-red-500/15 text-red-600 dark:text-red-400"
      )}
    >
      {pass ? <ShieldCheck className="h-3 w-3" /> : <ShieldOff className="h-3 w-3" />}
      {pass ? "PASS" : "FAIL"}
    </span>
  );
}

function RiskBar({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  const color =
    pct < 30
      ? "bg-emerald-500"
      : pct < 60
      ? "bg-amber-400"
      : "bg-red-500";
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--border-surface)]">
        <div className={cn("h-full rounded-full transition-all", color)} style={{ width: `${pct}%` }} />
      </div>
      <span className="w-7 text-right text-[10px] text-[var(--text-muted)]">{pct}%</span>
    </div>
  );
}

function PillList({ items, color }: { items: string[]; color: string }) {
  if (!items || items.length === 0) return <span className="text-[11px] text-[var(--text-muted)]">none</span>;
  return (
    <div className="flex flex-wrap gap-1">
      {items.map((item) => (
        <span key={item} className={cn("rounded-full px-2 py-0.5 text-[10px] font-medium", color)}>
          {item}
        </span>
      ))}
    </div>
  );
}

function SectionCard({
  title,
  passed,
  children,
}: {
  title: string;
  passed: boolean;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-xl border p-3 space-y-2",
        passed
          ? "border-emerald-500/20 bg-emerald-500/5"
          : "border-red-500/20 bg-red-500/5"
      )}
    >
      <div className="flex items-center justify-between">
        <span className="text-[12px] font-semibold text-[var(--text-secondary)]">{title}</span>
        <Badge pass={passed} />
      </div>
      {children}
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-0.5">
      <span className="text-[10px] font-medium uppercase tracking-wide text-[var(--text-muted)]">
        {label}
      </span>
      <div className="text-[11px] text-[var(--text-secondary)]">{children}</div>
    </div>
  );
}

export function GuardrailsTraceSection({ trace }: Props) {
  const { input, output } = trace;

  return (
    <div className="space-y-3">
      {/* Header */}
      <div className="flex items-center gap-2 pb-1">
        <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/10">
          <ShieldAlert className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
        </div>
        <div>
          <p className="text-[12px] font-semibold text-[var(--text-secondary)]">Guardrails</p>
          <p className="text-[10px] text-[var(--text-muted)]">Input + output safety evaluation</p>
        </div>
      </div>

      {/* Input Guard */}
      {input ? (
        <SectionCard title="Input Guardrail" passed={input.passed}>
          <Row label="Injection detected">
            <span className={input.injection_detected ? "text-red-500 font-medium" : "text-emerald-500"}>
              {input.injection_detected ? "Yes — blocked" : "No"}
            </span>
          </Row>

          <Row label="PII detected">
            <PillList
              items={input.pii_detected}
              color="bg-amber-500/15 text-amber-600 dark:text-amber-400"
            />
          </Row>

          {input.sanitized_query && (
            <Row label="Sanitized query">
              <span className="font-mono text-[10px] break-all">{input.sanitized_query}</span>
            </Row>
          )}

          <Row label="Risk score">
            <RiskBar score={input.risk_score} />
          </Row>

          <Row label="Reason">
            <span className="leading-relaxed">{input.reason}</span>
          </Row>

          <Row label="Engine">
            <span className="flex items-center gap-1">
              <Cpu className="h-3 w-3 text-[var(--text-muted)]" />
              {input.engine}
            </span>
          </Row>
        </SectionCard>
      ) : (
        <div className="rounded-xl border border-dashed border-[var(--border-strong)] px-3 py-2.5 text-[11px] text-[var(--text-muted)]">
          Input guardrail did not run.
        </div>
      )}

      {/* Output Guard */}
      {output ? (
        <SectionCard title="Output Guardrail" passed={output.passed}>
          <Row label="Prompt leakage">
            <span className={output.prompt_leakage ? "text-red-500 font-medium" : "text-emerald-500"}>
              {output.prompt_leakage ? "Detected — redacted" : "None"}
            </span>
          </Row>

          <Row label="PII exfiltration">
            <PillList
              items={output.pii_exfiltration}
              color="bg-amber-500/15 text-amber-600 dark:text-amber-400"
            />
          </Row>

          <Row label="Reason">
            <span className="leading-relaxed">{output.reason}</span>
          </Row>

          <Row label="Engine">
            <span className="flex items-center gap-1">
              <Cpu className="h-3 w-3 text-[var(--text-muted)]" />
              {output.engine}
            </span>
          </Row>
        </SectionCard>
      ) : (
        <div className="rounded-xl border border-dashed border-[var(--border-strong)] px-3 py-2.5 text-[11px] text-[var(--text-muted)]">
          Output guardrail did not run.
        </div>
      )}
    </div>
  );
}
