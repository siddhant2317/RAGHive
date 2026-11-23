import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { ApiClient } from "../api/client";
import type { ChatDocument, SearchScope } from "../api/types";
import { useAuth } from "./use-auth";

type ChatDocsData = { items: ChatDocument[]; scope: SearchScope };

const errorText = (err: unknown, fallback: string) => (err instanceof Error ? err.message : fallback);

/**
 * The files attached to one chat (what its questions are answered from), plus the user's
 * whole library for the "add from library" picker. The server decides the real scope for
 * every question; this only mirrors it so the UI can show it.
 */
export function useChatDocuments(chatId?: string) {
  const { idToken } = useAuth();
  const queryClient = useQueryClient();
  const token = idToken || undefined;
  const filesKey = ["chat-documents", chatId, idToken] as const;

  const filesQuery = useQuery({
    queryKey: filesKey,
    queryFn: () => ApiClient.getChatDocuments(chatId as string, token),
    enabled: Boolean(chatId),
  });

  const libraryQuery = useQuery({
    queryKey: ["documents", idToken],
    queryFn: () => ApiClient.getDocuments(token),
    staleTime: 30_000,
  });

  const files = filesQuery.data?.items ?? [];
  const library = libraryQuery.data?.items ?? [];

  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: ["chat-documents", chatId] });
    queryClient.invalidateQueries({ queryKey: ["documents"] });
  };

  const scopeFor = (items: ChatDocument[]): SearchScope =>
    items.some((d) => d.enabled) ? "selected" : library.length > 0 ? "library" : "all";

  const toggle = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) =>
      ApiClient.setChatDocumentEnabled(chatId as string, id, enabled, token),
    // Flip the chip immediately; the refetch in onSettled confirms or rolls it back.
    onMutate: ({ id, enabled }) => {
      queryClient.setQueryData<ChatDocsData>(filesKey, (old) => {
        if (!old) return old;
        const items = old.items.map((d) => (d.id === id ? { ...d, enabled } : d));
        return { items, scope: scopeFor(items) };
      });
    },
    onError: (err) => toast.error(errorText(err, "Could not update the file")),
    onSettled: refresh,
  });

  const detach = useMutation({
    mutationFn: (id: string) => ApiClient.detachChatDocument(chatId as string, id, token),
    onError: (err) => toast.error(errorText(err, "Could not remove the file")),
    onSettled: refresh,
  });

  const attach = useMutation({
    mutationFn: (id: string) => ApiClient.attachChatDocument(chatId as string, id, token),
    onError: (err) => toast.error(errorText(err, "Could not add the file")),
    onSettled: refresh,
  });

  const attachedIds = new Set(files.map((d) => d.id));

  return {
    files,
    library,
    /** Library files not yet attached to this chat. */
    available: library.filter((d) => !attachedIds.has(d.id)),
    scope: (filesQuery.data?.scope ?? (library.length > 0 ? "library" : "all")) as SearchScope,
    libraryCount: library.length,
    isLoading: filesQuery.isLoading,
    toggle: (id: string, enabled: boolean) => toggle.mutate({ id, enabled }),
    detach: (id: string) => detach.mutate(id),
    attach: (id: string) => attach.mutate(id),
    refresh,
  };
}
