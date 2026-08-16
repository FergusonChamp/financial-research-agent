import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("UI crashed:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div
          style={{
            padding: 24,
            color: "#f5a524",
            background: "#070b14",
            fontFamily: "Consolas, monospace",
            whiteSpace: "pre-wrap",
          }}
        >
          <h1 style={{ color: "#e11d2e", marginTop: 0 }}>Workspace UI Error</h1>
          <div>{this.state.error.message}</div>
          <div style={{ marginTop: 12, color: "#9aabc4", fontSize: 12 }}>
            {this.state.error.stack}
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
