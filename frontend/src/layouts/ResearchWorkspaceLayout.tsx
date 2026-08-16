import type { ReactNode } from "react";
import "./ResearchWorkspaceLayout.css";

interface Props {
  header: ReactNode;
  left: ReactNode;
  right: ReactNode;
  bottom: ReactNode;
}

export function ResearchWorkspaceLayout({ header, left, right, bottom }: Props) {
  return (
    <div className="workspace">
      {header}
      <div className="workspace-main">
        <section className="workspace-left">{left}</section>
        <aside className="workspace-right">{right}</aside>
      </div>
      <footer className="workspace-bottom">{bottom}</footer>
    </div>
  );
}
