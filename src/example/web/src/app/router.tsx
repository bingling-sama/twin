import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
  NavLink,
  useNavigate,
} from "react-router-dom";
import Search from "../pages/Search";
import DiscoverPage from "../features/discover/DiscoverPage";
import Browse from "../pages/Browse";
import Manage from "../pages/Manage";
import { useSession } from "./session-context";
import { CompareDrawer } from "../shared/preview/CompareDrawer";

/**
 * Top navigation header with brand title, horizontally scrollable nav links, and compare pill button.
 */
function NavigationHeader() {
  const { compareReference, compareCandidate, setCompareOpen } = useSession();
  const compareCount = (compareReference ? 1 : 0) + (compareCandidate ? 1 : 0);

  const navLinkClass = ({ isActive }: { isActive: boolean }) => `
    px-4 py-3 text-sm font-medium border-b-2 transition-colors shrink-0 whitespace-nowrap cursor-pointer
    ${
      isActive
        ? "text-brand-green-dark border-brand-green-dark font-semibold"
        : "text-steel border-transparent hover:text-ink hover:border-hairline-strong"
    }
  `;

  return (
    <header className="sticky top-0 z-40 bg-white border-b border-hairline shadow-xs">
      <div className="max-w-[1400px] mx-auto px-6 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center justify-between gap-4">
          <h1 className="text-[20px] font-semibold text-ink tracking-tight flex items-center gap-2">
            <span>Twin</span>
            <span className="text-brand-green-dark">·</span>
            <span className="text-slate font-normal text-base">Texture Workbench</span>
          </h1>

          {/* Mobile/Narrow screen compare pill */}
          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            className="sm:hidden px-3 py-1.5 bg-surface border border-hairline rounded-full text-xs font-semibold text-ink flex items-center gap-1.5 cursor-pointer hover:bg-hairline transition-colors shadow-xs"
          >
            <span className="w-2 h-2 rounded-full bg-brand-green animate-pulse" />
            <span>对比 ({compareCount}/2)</span>
          </button>
        </div>

        <div className="flex items-center gap-4 justify-between sm:justify-end">
          {/* Horizontal scroll on narrow screens */}
          <nav className="flex gap-1 overflow-x-auto no-scrollbar py-0.5" aria-label="Main Navigation">
            <NavLink to="/search" className={navLinkClass}>
              搜索
            </NavLink>
            <NavLink to="/discover" className={navLinkClass}>
              发现
            </NavLink>
            <NavLink to="/library" className={navLinkClass}>
              素材库
            </NavLink>
            <NavLink to="/manage" className={navLinkClass}>
              管理
            </NavLink>
          </nav>

          {/* Desktop compare pill button */}
          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            className="hidden sm:flex px-3.5 py-1.5 bg-surface border border-hairline rounded-full text-xs font-semibold text-ink items-center gap-1.5 cursor-pointer hover:bg-hairline transition-colors shadow-xs shrink-0"
          >
            <span className="w-2 h-2 rounded-full bg-brand-green" />
            <span>对比 ({compareCount}/2)</span>
          </button>
        </div>
      </div>
    </header>
  );
}

/**
 * Core application routes component without router wrapper (used in tests with MemoryRouter).
 */
export function AppRoutes() {
  const session = useSession();
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-surface flex flex-col text-ink font-sans antialiased">
      <NavigationHeader />

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-6 py-6">
        <div className="bg-white border border-hairline rounded-2xl p-6 shadow-xs min-h-[75vh]">
          <Routes>
            <Route path="/" element={<Navigate to="/search" replace />} />
            <Route path="/search" element={<Search />} />
            <Route path="/discover" element={<DiscoverPage />} />
            <Route path="/library" element={<Browse />} />
            <Route path="/manage" element={<Manage />} />
            <Route path="*" element={<Navigate to="/search" replace />} />
          </Routes>
        </div>
      </main>

      {/* Global Compare Drawer bound to session state */}
      <CompareDrawer
        open={session.compareOpen}
        reference={session.compareReference}
        candidate={session.compareCandidate}
        onClose={() => session.setCompareOpen(false)}
        onSwap={session.swapCompare}
        onClearSlot={(slot) => {
          if (slot === "reference") session.setCompareReference(null);
          else session.setCompareCandidate(null);
        }}
        onSearchWithAsset={(asset) => {
          session.setCompareOpen(false);
          session.queueSearchWithAsset(asset);
          navigate("/search");
        }}
      />
    </div>
  );
}

/**
 * Main application router wrapping AppRoutes in BrowserRouter.
 */
export function AppRouter() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
