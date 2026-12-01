import { SessionProvider } from "./app/session-store";
import { AppRouter } from "./app/router";

/**
 * Root Application component wrapping AppRouter inside SessionProvider.
 */
export default function App() {
  return (
    <SessionProvider>
      <AppRouter />
    </SessionProvider>
  );
}
