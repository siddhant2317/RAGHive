"use client";

import React, { useRef, useState } from "react";
import { ArrowUp, FilePlus2, Library, Loader2, Paperclip } from "lucide-react";
import { useChatStore } from "@/lib/store/use-chat-store";
import { toast } from "sonner";
import { ApiClient } from "@/lib/api/client";
import { useAuth } from "@/lib/hooks/use-auth";
import { useChatDocuments } from "@/lib/hooks/use-chat-documents";
import { cn } from "@/lib/utils/cn";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ChatFilesBar } from "./chat-files";

interface ComposerProps {
  onSend: (message: string) => void;
  disabled?: boolean;
  /** The conversation. Uploaded files attach to it, and its questions search only its enabled files. */
  chatId?: string;
}

export function Composer({ onSend, disabled = false, chatId }: ComposerProps) {
  const [input, setInput] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const { isStreaming } = useChatStore();
  const { idToken } = useAuth();
  const fileRef = useRef<HTMLInputElement>(null);
  const { files, available, scope, libraryCount, attach, refresh } = useChatDocuments(chatId);

  const enabledFiles = files.filter((f) => f.enabled);
  const busy = disabled || isStreaming;
  const canSend = Boolean(input.trim()) && !busy && !isUploading;

  const placeholder =
    scope === "selected"
      ? enabledFiles.length === 1
        ? `Ask about ${enabledFiles[0].filename}…`
        : `Ask about your ${enabledFiles.length} selected files…`
      : scope === "library"
        ? "Ask across all your documents…"
        : "Ask anything about your documents…";

  const resize = () => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`;
    }
  };

  const handleSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!canSend) return;
    onSend(input.trim());
    setInput("");
    requestAnimationFrame(resize);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setIsUploading(true);
    try {
      // Uploading from inside a chat attaches the file to that chat, so the next question
      // is answered from it (and not from whatever else is in your library).
      const result = await ApiClient.uploadDocument(file, idToken || undefined, chatId);
      refresh();

      const extraDetails = [
        result.tablesCount ? `${result.tablesCount} tables` : null,
        result.chartsCount ? `${result.chartsCount} charts` : null,
      ]
        .filter(Boolean)
        .join(", ");
      const parserLabel = result.parserUsed ? ` via ${result.parserUsed}` : "";
      const replaced = result.replacedPrevious ? " It replaced your earlier copy of this file." : "";

      toast.success(`Added ${file.name}`, {
        description: `${result.chunkCount} chunks indexed${extraDetails ? ` (${extraDetails})` : ""}${parserLabel}.${replaced}`,
      });
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Document upload failed");
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="mx-auto w-full max-w-[760px] px-6 pb-5 pt-1">
      {chatId && <ChatFilesBar chatId={chatId} disabled={busy} />}

      <form
        onSubmit={handleSubmit}
        className="flex items-end gap-2 rounded-[26px] border border-[var(--border-surface)] bg-[var(--bg-surface)] p-2 shadow-md transition-[border-color,box-shadow] focus-within:border-[var(--accent-primary-border)] focus-within:shadow-[var(--shadow-md),0_0_0_4px_var(--accent-primary-light)]"
      >
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              disabled={isUploading || busy}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-subtle)] hover:text-ink disabled:opacity-50"
              title="Add files to this chat"
              aria-label="Add files to this chat"
            >
              {isUploading ? (
                <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
              ) : (
                <Paperclip className="h-4 w-4" />
              )}
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent side="top" align="start" className="w-[280px]">
            <DropdownMenuItem onSelect={() => fileRef.current?.click()} className="gap-2 py-2">
              <FilePlus2 className="h-3.5 w-3.5 text-[var(--text-muted)]" />
              Upload a PDF, TXT or Markdown file
            </DropdownMenuItem>
            {chatId && (
              <>
                <DropdownMenuSeparator />
                <p className="px-2 pb-1 pt-1.5 text-[10px] font-medium uppercase tracking-wide text-[var(--text-muted)]">
                  From your library
                </p>
                {available.length === 0 ? (
                  <p className="px-2 pb-2 text-[11px] text-[var(--text-muted)]">
                    {libraryCount === 0 ? "No uploaded documents yet." : "Everything in your library is already in this chat."}
                  </p>
                ) : (
                  <div className="max-h-[220px] overflow-y-auto">
                    {available.map((doc) => (
                      <DropdownMenuItem key={doc.id} onSelect={() => attach(doc.id)} className="gap-2 py-1.5">
                        <Library className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                        <span className="min-w-0 flex-1 truncate" title={doc.filename}>
                          {doc.filename}
                        </span>
                        <span className="font-mono text-[10px] text-[var(--text-muted)]">{doc.chunkCount}</span>
                      </DropdownMenuItem>
                    ))}
                  </div>
                )}
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
        <input ref={fileRef} type="file" accept=".pdf,.txt,.md" className="hidden" onChange={handleFile} />

        <textarea
          ref={textareaRef}
          value={input}
          onChange={(e) => {
            setInput(e.target.value);
            resize();
          }}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          aria-label="Message"
          rows={1}
          disabled={busy}
          className="max-h-[200px] min-h-[36px] flex-1 resize-none bg-transparent py-2 text-[14px] leading-relaxed text-ink placeholder:text-[var(--text-muted)] focus:outline-none disabled:opacity-60"
        />

        <button
          type="submit"
          disabled={!canSend}
          aria-label={isStreaming ? "Running" : "Send message"}
          className={cn(
            "flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors",
            canSend
              ? "bg-[var(--accent-primary)] text-[var(--accent-contrast)] hover:bg-[var(--accent-primary-hover)]"
              : "cursor-not-allowed bg-[var(--bg-subtle)] text-[var(--text-muted)]"
          )}
        >
          {isStreaming ? (
            <span className="h-3 w-3 animate-pulse rounded-[3px] bg-current" />
          ) : (
            <ArrowUp className="h-4 w-4" strokeWidth={2.4} />
          )}
        </button>
      </form>
      <p className="mt-2 text-center text-[11px] text-[var(--text-muted)]">
        Every answer ships with its plan, evidence, and citations. Shift+Enter for a new line.
      </p>
    </div>
  );
}
