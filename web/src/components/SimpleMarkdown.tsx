import React from "react";

function renderInlineMd(line: string): React.ReactNode[] {
  const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={i}
          style={{
            background: "#f1f5f9",
            padding: "0 4px",
            borderRadius: 3,
            fontSize: "0.92em",
            fontFamily: "ui-monospace, Consolas, monospace",
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

export function SimpleMarkdown({ text }: { text: string }) {
  const lines = String(text || "").split("\n");
  return (
    <div style={{ fontSize: 13, lineHeight: 1.5 }}>
      {lines.map((raw, idx) => {
        const line = raw.trimEnd();
        if (!line.trim()) return <div key={idx} style={{ height: 5 }} />;
        if (line.startsWith("### ")) {
          return (
            <div key={idx} style={{ fontWeight: 700, marginTop: 6, marginBottom: 2, color: "#111827" }}>
              {renderInlineMd(line.slice(4))}
            </div>
          );
        }
        if (line.startsWith("## ")) {
          return (
            <div key={idx} style={{ fontWeight: 800, marginTop: 6, marginBottom: 2, color: "#111827" }}>
              {renderInlineMd(line.slice(3))}
            </div>
          );
        }
        const bulletMatch = line.match(/^\s*[-*]\s+(.*)$/);
        if (bulletMatch) {
          return (
            <div key={idx} style={{ paddingLeft: 12, textIndent: -9, marginBottom: 2 }}>
              • {renderInlineMd(bulletMatch[1])}
            </div>
          );
        }
        return (
          <div key={idx} style={{ marginBottom: 2 }}>
            {renderInlineMd(line)}
          </div>
        );
      })}
    </div>
  );
}
