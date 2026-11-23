"use client";

import React from "react";
import { Eye, EyeOff, FileText, Info, X } from "lucide-react";
import { useChatDocuments } from "@/lib/hooks/use-chat-documents";
import type { SearchScope } from "@/lib/api/types";
import { cn } from "@/lib/utils/cn";

/** One plain sentence about what the next question will search. */
export function scopeSummary(scope: SearchScope, enabledCount: number, libraryCount: number): string {
  if (scope === "selected") {
    return enabledCount === 1 ? "Answering from 1 selected file" : `Answering from ${enabledCount} selected files`;
  }
  if (scope === "library") {
    return `No file selected, searching all ${libraryCount} of your documents`;
  }
  return "No documents uploaded yet, using the built-in demo notes";
}

/**
 * The files in this conversation, shown above the message box (like Claude's attachments).
 * Each file can be switched off without removing it, or removed from the chat entirely.
 * Removing from a chat never deletes the file from your library.
 */
export function ChatFilesBar({ chatId, disabled = false }: { chatId: string; disabled?: boolean }) {
  const { files, scope, libraryCount, toggle, detach } = useChatDocuments(chatId);

  if (files.length === 0) return null;

  const enabledCount = files.filter((f) => f.enabled).length;

  return (
    <div className="mb-2" aria-label="Files in this chat">
      <ul className="flex flex-wrap gap-1.5">
        {files.map((file) => {
          const isPdf = file.filename.toLowerCase().endsWith(".pdf");
          return (
            <li
              key={file.id}
              className={cn(
                "group flex items-center gap-2 rounded-xl border bg-[var(--bg-surface)] py-1 pl-1.5 pr-1 text-xs shadow-2xs transition-colors",
                file.enabled
                  ? "border-[var(--accent-primary-border)]"
                  : "border-[var(--border-surface)] opacity-60"
              )}
            >
              <span
                className={cn(
                  "flex h-5 w-5 shrink-0 items-center justify-center rounded text-[9px] font-bold",
                  isPdf ? "bg-rose-500/15 text-rose-500" : "bg-[var(--bg-subtle)] text-[var(--text-muted)]"
                )}
                aria-hidden="true"
              >
                {isPdf ? "PDF" : <FileText className="h-3 w-3" />}
              </span>
              <span
                className={cn("max-w-[200px] truncate font-medium text-ink", !file.enabled && "line-through")}
                title={file.filename}
              >
                {file.filename}
              </span>
              <span className="font-mono text-[10px] text-[var(--text-muted)]">{file.chunkCount} chunks</span>

              <button
                type="button"
                role="switch"
                aria-checked={file.enabled}
                aria-label={file.enabled ? `Stop searching ${file.filename}` : `Search ${file.filename}`}
                title={file.enabled ? "Searching this file. Click to exclude it" : "Excluded. Click to search it again"}
                disabled={disabled}
                onClick={() => toggle(file.id, !file.enabled)}
                className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-ink disabled:cursor-not-allowed"
              >
                {file.enabled ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              </button>
              <button
                type="button"
                aria-label={`Remove ${file.filename} from this chat`}
                title="Remove from this chat (stays in your library)"
                disabled={disabled}
                onClick={() => detach(file.id)}
                className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-ink disabled:cursor-not-allowed"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </li>
          );
        })}
      </ul>
      <p className="mt-1.5 flex items-center gap-1 text-[11px] text-[var(--text-muted)]" role="status">
        <Info className="h-3 w-3" aria-hidden="true" />
        {scopeSummary(scope, enabledCount, libraryCount)}
      </p>
    </div>
  );
}
