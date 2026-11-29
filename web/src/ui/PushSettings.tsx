import { Bell, BellOff } from "lucide-react";
import type { ProactivePush, PushUiState } from "./usePush";

const BLOCKED_LABEL = {
  unsupported: "このブラウザは通知に未対応",
  "ios-install": "ホーム画面に追加で有効化",
  denied: "通知がブロックされています",
} as const;

const ERROR_DETAIL: Record<string, string> = {
  "Notification permission was denied.": "通知の許可が拒否されました。",
  "Notifications are not available in this browser.":
    "このブラウザは通知に未対応です。",
  "Service workers are not available in this browser.":
    "このブラウザは Service Worker に未対応です。",
  "Service worker registration timed out.":
    "Service Worker の準備がタイムアウトしました。",
  "Push subscription is missing its encryption keys.":
    "Push 購読の暗号化キーが不足しています。",
};

const detailText = (detail: string): string => ERROR_DETAIL[detail] ?? detail;

function pushView(state: PushUiState): { label: string; tone: string; action: string; isDisable: boolean; disabled: boolean } {
  switch (state.kind) {
    case "loading":
      return { label: "通知を確認中…", tone: "text-ink-muted", action: "通知をオンにする", isDisable: false, disabled: true };
    case "blocked":
      return {
        label: BLOCKED_LABEL[state.reason],
        tone: state.reason === "denied" ? "text-rose-300" : state.reason === "ios-install" ? "text-amber-200" : "text-ink-muted",
        action: "通知をオンにする", isDisable: false, disabled: true,
      };
    case "off":
      return { label: "通知オフ", tone: "text-ink-muted", action: state.canWebPush ? "通知をオンにする" : "タブ通知をオンにする", isDisable: false, disabled: false };
    case "on":
      return state.webPush
        ? { label: "通知オン", tone: "text-teal-glow", action: "通知をオフにする", isDisable: true, disabled: false }
        : { label: "タブ通知のみ有効", tone: "text-teal-glow", action: "タブ通知が有効", isDisable: false, disabled: true };
    case "error":
      return { label: "通知の設定に失敗", tone: "text-rose-300", action: "再試行", isDisable: state.failed === "disable", disabled: false };
  }
}

export function PushSettings({ state: pushState, busy: pushBusy, enable, disable }: ProactivePush) {
  const view = pushView(pushState);

  return (
    <details className="relative text-sm">
      <summary className="cursor-pointer rounded-lg border border-line bg-panel px-3 py-1.5">
        通知
      </summary>
      <div className="absolute right-0 z-10 mt-2 w-64 rounded-xl border border-line bg-panel p-3 shadow-lg">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[0.72rem] font-medium">
            {pushState.kind === "on" ? <Bell size={13} aria-hidden="true" /> : <BellOff size={13} aria-hidden="true" />}
            プロアクティブ通知
          </span>
          <span className={`text-right text-[0.62rem] ${view.tone}`}>{view.label}</span>
        </div>
        {pushState.kind === "blocked" && pushState.reason === "ios-install" ? (
          <p className="mt-1 text-[0.6rem] leading-snug text-amber-200/80">
            共有 → ホーム画面に追加 で起動すると Web Push を有効化できます。
          </p>
        ) : null}
        {pushState.kind === "error" ? (
          <p className="mt-1 text-[0.6rem] leading-snug text-rose-300/80">{detailText(pushState.detail)}</p>
        ) : null}
        <button
          type="button" disabled={view.disabled || pushBusy}
          onClick={view.isDisable ? disable : enable}
          className="mt-2 w-full rounded-lg border border-line bg-panel-raised px-2 py-1.5 text-[0.7rem] text-ink transition enabled:hover:border-violet-glow/45 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {view.action}
        </button>
      </div>
    </details>
  );
}
