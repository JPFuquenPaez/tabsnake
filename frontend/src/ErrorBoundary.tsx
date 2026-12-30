// Top-level error boundary: a render-time crash in any component used to
// take the whole app down to a blank page with the error only in the
// console. This renders a readable fallback with a reload button and logs
// the component stack for debugging.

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
    console.error("render crash:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="error-boundary">
          <h2>The app crashed</h2>
          <p className="muted">{this.state.error.message || String(this.state.error)}</p>
          <p className="muted small">
            The error is also logged to the browser console (with the component stack).
          </p>
          <button className="primary" onClick={() => window.location.reload()}>
            Reload the app
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
