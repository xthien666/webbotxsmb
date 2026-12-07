export type TabId = "results" | "leaderboard" | "lab" | "audit";
export type TargetKind = "lo2_nhay" | "de2" | "de3" | "de_dan" | "xien";
export type BotGroupFilter = "all" | "youtube" | "core";
export type ComparePreset = "top4" | "yt7" | "top6" | "all";

export interface ChatItem {
  role: "user" | "bot";
  text: string;
  model?: string;
  cards?: any[];
}

export const LINE_COLORS = [
  "#c81e1e",
  "#1d4ed8",
  "#15803d",
  "#b45309",
  "#6d28d9",
  "#0f766e",
  "#475569",
];

export const STATION_LABELS: Record<string, string> = {
  ha_noi: "Hà Nội",
  quang_ninh: "Quảng Ninh",
  bac_ninh: "Bắc Ninh",
  hai_phong: "Hải Phòng",
  nam_dinh: "Nam Định",
  thai_binh: "Thái Bình",
};

export const TARGET_TABS: ReadonlyArray<[TargetKind, string]> = [
  ["lo2_nhay", "Lô 2 số (27k→99k)"],
  ["de2", "Đề 2 số (1k→95k)"],
  ["de3", "3 càng (1k→900k)"],
  ["de_dan", "Dàn Đề 8–20 số"],
  ["xien", "Xiên 2 & Xiên 3"],
];

export function filterBotsByGroup(items: any[], group: BotGroupFilter): any[] {
  if (group === "youtube") {
    return items.filter((b) => String(b.agent_id || "").startsWith("bot_yt_"));
  }
  if (group === "core") {
    return items.filter((b) => !String(b.agent_id || "").startsWith("bot_yt_"));
  }
  return items;
}
