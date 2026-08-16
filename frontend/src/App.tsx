import { BottomTabs } from "./components/BottomTabs";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { ResearchMonitor } from "./components/ResearchMonitor";
import { StockHeader } from "./components/StockHeader";
import { ResearchWorkspaceLayout } from "./layouts/ResearchWorkspaceLayout";

export default function App() {
  return (
    <ResearchWorkspaceLayout
      header={<StockHeader />}
      left={<ChatWorkspace />}
      right={<ResearchMonitor />}
      bottom={<BottomTabs />}
    />
  );
}
