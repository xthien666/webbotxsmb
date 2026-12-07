import React from "react";

export interface XsmbBoardProps {
  prizes: Record<string, string[]>;
  headsTable?: Record<string, string[]>;
  highlightNumbers?: string[];
  highlightMode?: "lo2" | "de2_gdb" | "de3_gdb";
  compact?: boolean;
  showHeads?: boolean;
  onNumberClick?: (num: string) => void;
}

export function XsmbBoardTable({
  prizes,
  headsTable,
  highlightNumbers = [],
  highlightMode = "lo2",
  compact = false,
  showHeads = true,
  onNumberClick,
}: XsmbBoardProps) {
  const hlSet = new Set(highlightNumbers);

  const renderPrizeVal = (val: string, idx: number, isGdb = false) => {
    const tail2 = String(val).slice(-2).padStart(2, "0");
    const tail3 = String(val).slice(-3).padStart(3, "0");
    const isHl =
      highlightMode === "lo2"
        ? hlSet.has(tail2)
        : isGdb && (highlightMode === "de2_gdb" || highlightMode === "de3_gdb");
    const clickVal = isGdb && highlightMode === "de3_gdb" ? tail3 : tail2;
    const tipText =
      highlightMode === "de2_gdb" && isGdb
        ? `Số Đề 2 số (2 số cuối G.ĐB: ${tail2}) — bấm để tra cứu Chatbot`
        : highlightMode === "de3_gdb" && isGdb
        ? `Số 3 càng Đề (3 số cuối G.ĐB: ${tail3}) — bấm để tra cứu Chatbot`
        : isHl
        ? `Số Lô Bot chọn đánh (${tail2}) — bấm để tra cứu Chatbot`
        : `Bấm để tra cứu số ${tail2}`;

    if (!onNumberClick && !isHl) {
      return <span key={idx}>{val}</span>;
    }

    let content: React.ReactNode = val;
    if (isGdb && highlightMode === "de2_gdb" && val.length >= 2) {
      content = (
        <>
          <span style={{ opacity: 0.55 }}>{val.slice(0, -2)}</span>
          <span style={{ textDecoration: "underline", fontWeight: 900 }}>{val.slice(-2)}</span>
        </>
      );
    } else if (isGdb && highlightMode === "de3_gdb" && val.length >= 3) {
      content = (
        <>
          <span style={{ opacity: 0.55 }}>{val.slice(0, -3)}</span>
          <span style={{ textDecoration: "underline", fontWeight: 900 }}>{val.slice(-3)}</span>
        </>
      );
    }

    return (
      <button
        key={idx}
        type="button"
        className={`prize-btn ${isHl ? "prize-hl" : ""}`}
        title={tipText}
        onClick={(e) => {
          e.stopPropagation();
          onNumberClick?.(clickVal);
        }}
      >
        {content}
      </button>
    );
  };

  const tableEl = (
    <table className={`xsmb-table ${compact ? "compact" : ""}`}>
      <tbody>
        <tr>
          <td className="tier-label">ĐB</td>
          <td className="prize-gdb">{renderPrizeVal(prizes.gdb[0], 0, true)}</td>
        </tr>
        <tr>
          <td className="tier-label">G.1</td>
          <td className="prize-g1">{renderPrizeVal(prizes.g1[0], 0)}</td>
        </tr>
        <tr>
          <td className="tier-label">G.2</td>
          <td>
            <div className="prize-row-grid cols-2 prize-std">
              {prizes.g2.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.3</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g3.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.4</td>
          <td>
            <div className="prize-row-grid cols-4 prize-std">
              {prizes.g4.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.5</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g5.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.6</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g6.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.7</td>
          <td>
            <div className="prize-row-grid cols-4 prize-g7">
              {prizes.g7.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
      </tbody>
    </table>
  );

  if (!showHeads || !headsTable) {
    return tableEl;
  }

  return (
    <div className="xsmb-grid-wrap">
      {tableEl}
      <table className="heads-table">
        <thead>
          <tr>
            <th>Đầu</th>
            <th>Đuôi Lô (27 giải)</th>
          </tr>
        </thead>
        <tbody>
          {Object.keys(headsTable).map((h) => {
            const list: string[] = headsTable[h];
            return (
              <tr key={h}>
                <td className="head-col">{h}</td>
                <td className={list.length === 0 ? "mute" : ""}>
                  {list.length === 0 ? "câm" : list.join(", ")}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
