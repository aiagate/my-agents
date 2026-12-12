import {
  HttpAgent,
  type Message,
  type RunAgentInput,
  type RunAgentParameters,
  type Tool,
  type ToolMessage,
} from "@ag-ui/client";

export const APPROVAL_TOOL_NAME = "request_approval";

export const FRONTEND_TOOLS: Tool[] = [
  {
    name: APPROVAL_TOOL_NAME,
    description:
      "Ask the user for explicit approval before running destructive, external, or confirmation-required actions.",
    parameters: {
      type: "object",
      properties: {
        action: {
          type: "string",
          description: "Short summary of the action requiring user approval.",
        },
        detail: {
          type: "string",
          description: "Optional command or extra detail for the user to inspect.",
        },
      },
      required: ["action"],
    },
  },
];

export interface PendingApproval {
  toolCallId: string;
  action: string;
  detail?: string;
  rawArgs: string;
}

export function findLastAssistantIndex(messages: readonly Message[]): number {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === "assistant") {
      return i;
    }
  }
  return -1;
}

export function sliceNewTurnMessages(messages: readonly Message[]): Message[] {
  const lastAssistantIdx = findLastAssistantIndex(messages);
  return lastAssistantIdx >= 0 ? messages.slice(lastAssistantIdx + 1) : [...messages];
}

/**
 * Direct AG-UI HttpAgent subclass for server-owned history (`manage_message_history='server'`).
 * Keeps full message history locally for rendering while sending only new-turn messages on POST.
 */
export class ServerHistoryHttpAgent extends HttpAgent {
  protected override prepareRunAgentInput(parameters?: RunAgentParameters): RunAgentInput {
    const input = super.prepareRunAgentInput(parameters);
    return {
      ...input,
      messages: sliceNewTurnMessages(input.messages),
    };
  }

  override clone(): ServerHistoryHttpAgent {
    return super.clone() as ServerHistoryHttpAgent;
  }
}

export function extractToolResults(messages: readonly Message[]): Map<string, ToolMessage> {
  const results = new Map<string, ToolMessage>();
  for (const msg of messages) {
    if (msg.role === "tool") {
      results.set(msg.toolCallId, msg);
    }
  }
  return results;
}

export function parseApprovalArgs(rawArgs: string): { action: string; detail?: string } {
  const trimmed = rawArgs.trim();
  if (!trimmed) {
    return { action: "操作の承認" };
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const record = parsed as Record<string, unknown>;
      const action =
        typeof record.action === "string" && record.action.trim()
          ? record.action.trim()
          : typeof record.summary === "string" && record.summary.trim()
            ? record.summary.trim()
            : rawArgs;
      const detail =
        typeof record.detail === "string" && record.detail.trim()
          ? record.detail.trim()
          : typeof record.reason === "string" && record.reason.trim()
            ? record.reason.trim()
            : undefined;
      return detail ? { action, detail } : { action };
    }
  } catch {
    // Partial JSON while tool arguments are still streaming.
  }
  return { action: trimmed };
}

export function findPendingApproval(messages: readonly Message[]): PendingApproval | null {
  const toolResults = extractToolResults(messages);
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!msg || msg.role !== "assistant" || !msg.toolCalls?.length) {
      continue;
    }
    for (const call of msg.toolCalls) {
      if (call.function.name === APPROVAL_TOOL_NAME && !toolResults.has(call.id)) {
        const parsed = parseApprovalArgs(call.function.arguments);
        return {
          toolCallId: call.id,
          action: parsed.action,
          detail: parsed.detail,
          rawArgs: call.function.arguments,
        };
      }
    }
  }
  return null;
}

export async function loadThreadMessages(agUiUrl: string, threadId: string): Promise<Message[]> {
  const baseUrl = agUiUrl.replace(/\/+$/, "");
  const response = await fetch(`${baseUrl}/threads/${encodeURIComponent(threadId)}/messages`, {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`履歴の読み込みに失敗しました (HTTP ${response.status})`);
  }
  const data = (await response.json()) as { messages?: unknown };
  return Array.isArray(data.messages) ? (data.messages as Message[]) : [];
}

export async function deleteThreadMessages(agUiUrl: string, threadId: string): Promise<void> {
  const baseUrl = agUiUrl.replace(/\/+$/, "");
  const response = await fetch(`${baseUrl}/threads/${encodeURIComponent(threadId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(`スレッドの削除に失敗しました (HTTP ${response.status})`);
  }
}
