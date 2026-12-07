import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtCb, fmtPct } from "../api";
import {
  BotGroupFilter,
  LINE_COLORS,
  TARGET_TABS,
  TargetKind,
  filterBotsByGroup,
} from "../types";
import { SimpleMarkdown } from "./SimpleMarkdown";

interface LeaderboardTabProps {
  commentary: any;
  leaderboard: any;
  equityData: any;
  lbTarget: TargetKind;
  onTargetChange: (t: TargetKind) => void;
  botGroupFilter: BotGroupFilter;
  setBotGroupFilter: (g: BotGroupFilter) => void;
  totalBotsCount: number;
  openBotDetail: (agentId: string, target?: TargetKind) => void;
}

export default function LeaderboardTab({
  commentary,
  leaderboard,
  equityData,
  lbTarget,
  onTargetChange,
  botGroupFilter,
  setBotGroupFilter,
  totalBotsCount,
  openBotDetail,
}: LeaderboardTabProps) {
  const filteredAgents = filterBotsByGroup(leaderboard?.agents || [], botGroupFilter);
  const topChartAgents = filteredAgents.slice(0, 7);

  const subRuleByTarget = (a: any): string => {
    if (lbTarget === "lo2_nhay") return a.sizing_rule;
    if (lbTarget === "de2") return "Đề 2 số: từ 100k cb (tự vay âm & tăng gỡ · 1k ăn 95k)";
    if (lbTarget === "de3") return "3 càng Đề: từ 50k cb (tự vay âm & tăng gỡ · 1k ăn 900k)";
    if (lbTarget === "de_dan") return "Dàn Đề 8–20 số: ~240k cb chia đều (1k/số ăn 95k · tự vay âm)";
    return "Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65): ~160k cb (tự vay âm & gỡ)";
  };

  const actionLinkByTarget: Record<TargetKind, string> = {
    lo2_nhay: "Xem đánh Lô →",
    de2: "Xem đánh Đề →",
    de3: "Xem đánh 3 càng →",
    de_dan: "Xem Dàn Đề →",
    xien: "Xem vé Xiên →",
  };

  return (
    <>
      {commentary?.headline && (
        <section className="card">
          <div className="card-head">
            <h2 className="card-title">Bản tin Trọng tài v3 ({commentary.draw_date})</h2>
            <span className="badge badge-gray">{commentary.model_used}</span>
          </div>
          <div className="card-body">
            <div style={{ fontWeight: 700, marginBottom: 4 }}>{commentary.headline}</div>
            <SimpleMarkdown text={commentary.summary_md} />
          </div>
        </section>
      )}

      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">Bảng Xếp Hạng {totalBotsCount} AI Bot — Vốn khởi điểm 10.000.000 cb / ví</h2>
            <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
              Bấm vào bất kỳ Bot AI nào bên dưới để xem <b>hôm nay đánh gì, đánh ra sao</b>, trạng thái khung &amp; lịch sử 15 kỳ.
            </div>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
            {(
              [
                ["all", `Tất cả (${totalBotsCount})`],
                ["youtube", "7 Bot YouTube"],
                ["core", `Cơ Bản & Tự Học (${Math.max(0, totalBotsCount - 7)})`],
              ] as const
            ).map(([gk, glbl]) => (
              <button
                key={gk}
                type="button"
                className={`btn btn-sm ${botGroupFilter === gk ? "btn-primary" : ""}`}
                onClick={() => setBotGroupFilter(gk)}
              >
                {glbl}
              </button>
            ))}
            <span style={{ color: "#cbd5e1", margin: "0 2px" }}>|</span>
            {TARGET_TABS.map(([k, lbl]) => (
              <button
                key={k}
                className={`btn btn-sm ${lbTarget === k ? "btn-primary" : ""}`}
                onClick={() => onTargetChange(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
        <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th className="text-center">#</th>
                <th>AI Bot &amp; Luật đi vốn (bấm để xem chi tiết)</th>
                <th className="text-right">Tài sản (cb)</th>
                <th className="text-right">ROI</th>
                <th className="text-right">Max DD</th>
                <th className="text-right">Trúng 30d / Tổng</th>
                <th className="text-right">Ngày thường vs. Sự kiện</th>
                <th>Trọng tài v3</th>
              </tr>
            </thead>
            <tbody>
              {filteredAgents.map((a: any) => (
                <tr key={a.agent_id} className="clickable-row" onClick={() => openBotDetail(a.agent_id, lbTarget)}>
                  <td className="text-center">
                    <b>#{a.rank}</b>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="bot-link-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        openBotDetail(a.agent_id, lbTarget);
                      }}
                    >
                      {a.display_name}
                    </button>{" "}
                    {String(a.agent_id || "").startsWith("bot_yt_") && <span className="badge badge-blue">YT RAG</span>}
                    {a.agent_id === "bot_meta_adaptive" && <span className="badge badge-green">Tự Học</span>}
                    <div style={{ fontSize: 11, color: "#64748b" }}>
                      {subRuleByTarget(a)} ·{" "}
                      <span style={{ color: "#1d4ed8", fontWeight: 600 }}>{actionLinkByTarget[lbTarget]}</span>
                    </div>
                  </td>
                  <td className={`text-right ${a.ending_cb < 0 ? "neg" : ""}`}>
                    {fmtCb(a.ending_cb)}
                    {a.ending_cb < 0 && (
                      <div>
                        <span className="badge badge-red">VAY ÂM</span>
                      </div>
                    )}
                  </td>
                  <td className={`text-right ${a.cumulative_roi >= 0 ? "pos" : "neg"}`}>
                    {fmtPct(a.cumulative_roi, true)}
                  </td>
                  <td className="text-right">{fmtPct(a.max_drawdown)}</td>
                  <td className="text-right">
                    {(a.hit_rate_30d * 100).toFixed(1)}% / {(a.hit_rate_all * 100).toFixed(1)}%
                  </td>
                  <td className="text-right">
                    {(a.normal_hit_rate * 100).toFixed(1)}% vs.{" "}
                    <b>{a.event_days_count > 0 ? `${(a.event_hit_rate * 100).toFixed(1)}%` : "—"}</b>
                    <div style={{ fontSize: 11, color: "#64748b" }}>
                      ({a.event_days_count}d SK · p={a.event_vs_normal_p.toFixed(2)})
                    </div>
                  </td>
                  <td>
                    <span className={`badge ${a.ending_cb < 0 ? "badge-red" : "badge-gray"}`}>{a.referee_label}</span>
                    <div style={{ fontSize: 11, color: "#64748b" }}>
                      w={a.v3_weight.toFixed(3)} · p={a.paired_pvalue_all.toFixed(3)}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <h2 className="card-title">Đường cong Tài sản (NAV cb — 365 kỳ gần nhất, Top 7 Bot)</h2>
        </div>
        <div className="card-body" style={{ height: 340 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={equityData?.series || []}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="draw_date" tick={{ fontSize: 11 }} minTickGap={30} />
              <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${(Number(v) / 1_000_000).toFixed(1)}M`} />
              <Tooltip formatter={(val: any) => fmtCb(Number(val))} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {topChartAgents.map((a: any, i: number) => (
                <Line
                  key={a.agent_id}
                  type="monotone"
                  dataKey={a.agent_id}
                  name={a.display_name}
                  stroke={LINE_COLORS[i % LINE_COLORS.length]}
                  strokeWidth={
                    a.agent_id === "bot_meta_adaptive" || a.agent_id === "bot_e0_random" ? 2.2 : 1.5
                  }
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
    </>
  );
}
