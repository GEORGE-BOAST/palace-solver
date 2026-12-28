import { QueryClientProvider } from '@tanstack/react-query';
import {
  createHashHistory,
  createRootRoute,
  createRoute,
  createRouter,
  Link,
  Outlet,
  redirect,
  RouterProvider,
} from '@tanstack/react-router';
import { Eye, Gamepad2, Brain, Layers3 } from 'lucide-react';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { queryClient } from './lib/query';
import { HowPage } from './routes/HowPage';
import { FaceupPage } from './routes/FaceupPage';
import { PlayPage } from './routes/PlayPage';
import { RulesSheet, StrategySheet } from './routes/RulesSheet';
import { WatchPage } from './routes/WatchPage';
import './styles.css';

const tab =
  'inline-flex min-h-10 items-center gap-1.5 rounded-lg px-2.5 text-sm sm:px-3 font-semibold text-felt-100/80 transition focus-visible:outline-2 focus-visible:outline-gold data-[status=active]:bg-felt-100 data-[status=active]:text-felt-900';

const REPO = 'https://github.com/GEORGE-BOAST/palace-solver';
const footerLink =
  'inline-flex min-h-8 items-center underline underline-offset-2 hover:text-felt-100 focus-visible:outline-2 focus-visible:outline-gold';

function NotFound() {
  return (
    <div className="mx-auto mt-10 max-w-md rounded-2xl bg-black/25 p-5 text-center ring-1 ring-white/10">
      <h2 className="text-lg font-bold">There is no page at this address</h2>
      <p className="mt-1 text-sm text-felt-300">
        The trainer has four pages: Play, Watch, Study and How it works.
      </p>
      <Link
        to="/"
        className="mt-4 inline-flex min-h-10 items-center rounded-xl bg-gold px-4 font-semibold text-felt-950"
      >
        Go to Play
      </Link>
    </div>
  );
}

function Shell() {
  return (
    <div className="mx-auto flex min-h-dvh max-w-6xl flex-col px-3 pt-[max(0.5rem,env(safe-area-inset-top))] pb-[max(1rem,env(safe-area-inset-bottom))]">
      <header className="mb-3 flex items-center justify-between gap-2">
        <h1 className="font-[family-name:var(--font-card)] text-xl font-bold tracking-tight">
          Palace <span className="hidden text-felt-300 min-[400px]:inline">trainer</span>
        </h1>
        <div className="flex items-center gap-1">
          <nav aria-label="Mode" className="flex rounded-xl bg-black/25 p-1 ring-1 ring-white/10">
            <Link to="/" className={tab} activeOptions={{ exact: true }} data-testid="nav-play">
              <Gamepad2 className="hidden size-4 min-[420px]:block" /> Play
            </Link>
            <Link to="/watch" className={tab} data-testid="nav-watch">
              <Eye className="hidden size-4 min-[420px]:block" /> Watch
            </Link>
            <Link to="/study" className={tab} data-testid="nav-study">
              <Layers3 className="hidden size-4 min-[420px]:block" /> Study
            </Link>
            <Link to="/how" className={tab} data-testid="nav-how">
              <Brain className="hidden size-4 min-[520px]:block" /> How
              <span className="hidden sm:inline">it works</span>
            </Link>
          </nav>
          <RulesSheet />
        </div>
      </header>
      <main className="flex-1">
        <Outlet />
      </main>
      <footer
        className="mt-6 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 border-t border-white/10 pt-3 text-xs text-felt-300"
        data-testid="footer"
      >
        <StrategySheet
          trigger={
            <button type="button" className={footerLink} data-testid="strategy-open">
              Strategy in short
            </button>
          }
        />
        <a className={footerLink} href={`${REPO}/blob/main/FINDINGS.md`}>
          What the solver found
        </a>
        <a className={footerLink} href={REPO}>
          Source on GitHub
        </a>
        <a className={footerLink} href={`${REPO}/blob/main/LICENSE`}>
          MIT licence
        </a>
      </footer>
    </div>
  );
}

const rootRoute = createRootRoute({ component: Shell, notFoundComponent: NotFound });
const routeTree = rootRoute.addChildren([
  createRoute({ getParentRoute: () => rootRoute, path: '/', component: PlayPage }),
  createRoute({ getParentRoute: () => rootRoute, path: '/watch', component: WatchPage }),
  createRoute({ getParentRoute: () => rootRoute, path: '/study', component: FaceupPage }),
  // the Study page's first address: keep old links working
  createRoute({
    getParentRoute: () => rootRoute,
    path: '/faceup',
    beforeLoad: () => {
      throw redirect({ to: '/study' });
    },
  }),
  createRoute({ getParentRoute: () => rootRoute, path: '/how', component: HowPage }),
]);

// hash URLs (#/watch) work on any static host without rewrite rules
const router = createRouter({ routeTree, history: createHashHistory() });

declare module '@tanstack/react-router' {
  interface Register {
    router: typeof router;
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </StrictMode>,
);
