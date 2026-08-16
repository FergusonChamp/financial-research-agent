import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import "./theme/tokens.css";

const rootEl = document.getElementById("root");
if (!rootEl) {
  document.body.innerHTML =
    '<pre style="color:#f5a524;padding:24px">#root missing</pre>';
} else {
  try {
    createRoot(rootEl).render(
      <StrictMode>
        <ErrorBoundary>
          <App />
        </ErrorBoundary>
      </StrictMode>,
    );
  } catch (err) {
    rootEl.innerHTML = `<pre style="color:#f5a524;padding:24px;white-space:pre-wrap">${
      err instanceof Error ? err.stack || err.message : String(err)
    }</pre>`;
  }
}
