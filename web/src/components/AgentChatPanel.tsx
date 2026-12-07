import React from "react";
import { fmtShortCb } from "../api";
import { ChatItem } from "../types";
import { SimpleMarkdown } from "./SimpleMarkdown";

interface AgentChatPanelProps {
  messages: ChatItem[];
  chatBusy: boolean;
  chatInput: string;
  setChatInput: (s: string) => void;
  totalBotsCount: number;
  sendChat: (textToSend?: string) => void;
}

export function AgentChatPanel({
  messages,
  chatBusy,
  chatInput,
  setChatInput,
  totalBotsCount,
  sendChat,
}: AgentChatPanelProps) {
  return (
    <aside className="card chat-panel">
      <div className="card-head">
        <h2 className="card-title">Agent Chatbot — Tra cứu Số &amp; Trọng tài v3</h2>
        <span className="badge badge-blue">Gemini 3</span>
      </div>

      <div className="chat-messages">
        {messages.map((m, idx) => (
          <div key={idx} className={`chat-msg ${m.role}`}>
            <SimpleMarkdown text={m.text} />

            {m.cards?.map((card, cIdx) => {
              if (card.type === "number_lookup" && card.data?.matches_2d) {
                return (
                  <div key={cIdx} style={{ marginTop: 8 }}>
                    {card.data.matches_2d.map((item: any) => (
                      <div
                        key={item.number}
                        style={{
                          border: "1px solid #cbd5e1",
                          borderRadius: 4,
                          padding: 8,
                          marginTop: 6,
                          background: "#f8fafc",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                          <b>
                            Số <span style={{ color: "#c81e1e" }}>{item.number}</span>
                          </b>
                          <span className="badge badge-blue">
                            {item.consensus_lo2_count}/{item.total_bots} Bot trùng
                          </span>
                        </div>
                        <div style={{ fontSize: 11.5, color: "#475569", marginBottom: 6 }}>
                          Gan: <b>{item.dossier_21y.current_gap_days}d</b> (TB {item.dossier_21y.mean_gap_days}d, max{" "}
                          {item.dossier_21y.max_gap_21y}d) · 30d: <b>{item.dossier_21y.hits_last_30d}</b> nháy
                        </div>
                        {item.matching_bots_lo2.length > 0 ? (
                          <table className="data-table" style={{ fontSize: 11.5 }}>
                            <thead>
                              <tr>
                                <th>Bot</th>
                                <th className="text-right">Điểm cb</th>
                                <th className="text-right">Trúng 30d</th>
                              </tr>
                            </thead>
                            <tbody>
                              {item.matching_bots_lo2.map((b: any) => (
                                <tr key={b.agent_id}>
                                  <td>
                                    <b>#{b.rank}</b> {b.display_name}
                                    <div style={{ fontSize: 10.5, color: "#64748b" }}>
                                      p={b.v3_pvalue.toFixed(3)} · {b.referee_label}
                                    </div>
                                  </td>
                                  <td className="text-right">{fmtShortCb(b.alloc_cb)}</td>
                                  <td className="text-right">{b.hit_rate_30d_pct.toFixed(1)}%</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        ) : (
                          <div style={{ fontSize: 11.5, color: "#64748b" }}>
                            Không có Bot nào chọn số này trong danh sách Lô hôm nay.
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                );
              }
              return null;
            })}

            {m.model && m.role === "bot" && m.model !== "system" && (
              <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 4 }}>Nguồn trả lời: {m.model}</div>
            )}
          </div>
        ))}
        {chatBusy && <div className="chat-msg bot">Đang đối chiếu dữ liệu {totalBotsCount} Bot &amp; Trọng tài v3...</div>}
      </div>

      <div className="chat-chips">
        {["27, 68", "Top 5 AI dẫn đầu", "Backtest gan > 12 đuôi chẵn", "Giải thích p-value"].map((chip) => (
          <button key={chip} type="button" className="chip-btn" onClick={() => sendChat(chip)}>
            {chip}
          </button>
        ))}
      </div>

      <form
        className="chat-form"
        onSubmit={(e) => {
          e.preventDefault();
          sendChat();
        }}
      >
        <input
          className="input"
          placeholder="Nhập số bạn chọn (vd: 05, 27) hoặc hỏi..."
          value={chatInput}
          onChange={(e) => setChatInput(e.target.value)}
        />
        <button className="btn btn-primary" type="submit" disabled={chatBusy}>
          Gửi
        </button>
      </form>
    </aside>
  );
}
