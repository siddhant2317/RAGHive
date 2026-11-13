"use client";

import React, { useMemo } from "react";
import { Message } from "@/lib/api/types";
import { HexMark } from "../shared/hex-mark";
import { InlineVerificationBar } from "./inline-verification-bar";
import { MarkdownRenderer } from "./markdown-renderer";
import { useUIStore } from "@/lib/store/use-ui-store";
import { useChatStore } from "@/lib/store/use-chat-store";
import { FileText, ExternalLink } from "lucide-react";

interface MessageBubbleProps {
  message: Message;
}

function timeLabel(iso: string) {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === "user";
  const { setTracePanelOpen } = useUIStore();
  const { setActiveTrace, setActiveMessageId } = useChatStore();

  const handleOpenTrace = () => {
    if (message.trace) {
      setActiveTrace(message.trace);
      setActiveMessageId(message.id);
      setTracePanelOpen(true);
    }
  };

  // Extract distinct verified source documents and pages referenced in this message's trace
  const sources = useMemo(() => {
    if (!message.trace?.extractor?.subQueries) return [];
    const map = new Map<string, { doc: string; pages: Set<number> }>();
    for (const sq of message.trace.extractor.subQueries) {
      for (const chunk of sq.chunks || []) {
        if (chunk.keptForReasoning && chunk.sourceDocument) {
          if (!map.has(chunk.sourceDocument)) {
            map.set(chunk.sourceDocument, { doc: chunk.sourceDocument, pages: new Set() });
          }
          if (chunk.pageNumber) {
            map.get(chunk.sourceDocument)!.pages.add(chunk.pageNumber);
          }
        }
      }
    }
    return Array.from(map.values()).map((s) => ({
      doc: s.doc,
      pages: Array.from(s.pages).sort((a, b) => a - b),
    }));
  }, [message.trace]);

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[78%] rounded-[20px] rounded-br-md bg-[var(--accent-primary-light)] px-4 py-2.5">
          <p className="whitespace-pre-wrap text-[14px] leading-relaxed text-[var(--accent-contrast)]">
            {message.content}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="group flex gap-3.5">
      <div className="mt-0.5 shrink-0">
        <HexMark size="md" />
      </div>

      <div className="min-w-0 flex-1 space-y-2.5">
        <div className="flex items-center gap-2">
          <span className="text-[13px] font-semibold text-ink">RAGHive</span>
          <span className="tabular text-[11px] text-[var(--text-muted)] opacity-0 transition-opacity group-hover:opacity-100">
            {timeLabel(message.createdAt)}
          </span>
        </div>

        {/* Document Cover / Source Badges (ChatGPT / Claude / Perplexity style) */}
        {sources.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            <span className="text-[11px] font-medium text-[var(--text-muted)]">Sources used:</span>
            {sources.map((s) => (
              <button
                key={s.doc}
                onClick={handleOpenTrace}
                className="group inline-flex items-center gap-2 rounded-xl border border-[var(--border-surface)] bg-[var(--bg-surface)] px-2.5 py-1 text-xs transition-all hover:border-[var(--accent-primary-border)] hover:bg-[var(--bg-subtle)] shadow-2xs cursor-pointer"
                title={`Click to view verified evidence chunks from ${s.doc}`}
              >
                <div className="flex h-4 w-4 shrink-0 items-center justify-center rounded bg-rose-500/15 text-[8px] font-bold text-rose-500">
                  {s.doc.toLowerCase().endsWith(".pdf") ? "PDF" : "DOC"}
                </div>
                <span className="max-w-[220px] truncate font-medium text-ink group-hover:text-[var(--accent-primary)]">
                  {s.doc}
                </span>
                {s.pages.length > 0 && (
                  <span className="font-mono text-[10px] text-[var(--text-muted)]">
                    p.{s.pages.join(", ")}
                  </span>
                )}
                <ExternalLink className="h-2.5 w-2.5 text-[var(--text-muted)] opacity-0 group-hover:opacity-100 transition-opacity" />
              </button>
            ))}
          </div>
        )}

        {message.content ? (
          <MarkdownRenderer content={message.content} />
        ) : (
          <p className="text-[13px] italic text-[var(--text-muted)]">
            {message.pending ? "Waiting for review…" : "No answer was produced for this message."}
          </p>
        )}

        <InlineVerificationBar messageId={message.id} trace={message.trace} />
      </div>
    </div>
  );
}
