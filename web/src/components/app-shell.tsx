"use client";

import Image from "next/image";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { formatApiStatus } from "@/lib/format";
import { useAppContext } from "@/components/providers";
import { Icon, type IconName } from "@/components/icons";
import { withBasePath } from "@/lib/paths";
import { ActivityLogger } from "@/components/activity-logger";

const navigation: { href: string; label: string; icon: IconName }[] = [
  { href: "/", label: "Overview", icon: "home" },
  { href: "/eta", label: "Delivery time", icon: "clock" },
  { href: "/cancellation", label: "Cancellation risk", icon: "shield" },
  { href: "/support", label: "AI Support", icon: "chat" },
  { href: "/insights", label: "Customer intelligence", icon: "chart" },
  { href: "/settings", label: "System & settings", icon: "settings" },
  { href: "/tutorial", label: "Help & tutorial", icon: "book" },
];

function ThemeButton() {
  const { theme, themePreference, setThemePreference } = useAppContext();
  const order = ["system", "light", "dark"] as const;
  const next = order[(order.indexOf(themePreference) + 1) % order.length];
  const label = "Appearance: " + themePreference + ". Switch to " + next;
  return (
    <button className="icon-button" type="button" data-activity="switch_theme" onClick={() => setThemePreference(next)} aria-label={label} title={label}>
      <Icon name={themePreference === "system" ? "settings" : theme === "light" ? "sun" : "moon"} size={18} />
    </button>
  );
}

function InstallAction() {
  const { canInstall, isIos, isStandalone, installApp } = useAppContext();
  const [open, setOpen] = useState(false);
  const dialogRef = useRef<HTMLElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeButtonRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        return;
      }
      if (event.key !== "Tab" || !dialogRef.current) return;
      const focusable = Array.from(dialogRef.current.querySelectorAll<HTMLElement>("button, a[href], input, select, textarea, [tabindex]:not([tabindex='-1'])"));
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      previousFocus?.focus();
    };
  }, [open]);

  if (isStandalone || (!canInstall && !isIos)) return null;

  return (
    <>
      {canInstall ? (
        <button className="button button-soft button-small install-button" type="button" data-activity="install_app" onClick={() => void installApp()}>
          <Icon name="plus" size={16} /> Install App
        </button>
      ) : (
        <button className="button button-soft button-small install-button" type="button" data-activity="show_install_instructions" onClick={() => setOpen(true)}>
          <Icon name="plus" size={16} /> Add to Home
        </button>
      )}
      {open && (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setOpen(false);
        }}>
          <section ref={dialogRef} className="modal-card" role="dialog" aria-modal="true" aria-labelledby="install-title">
            <button ref={closeButtonRef} className="modal-close icon-button" type="button" onClick={() => setOpen(false)} aria-label="Close install instructions"><Icon name="close" /></button>
            <span className="eyebrow">A quicker way back</span>
            <h2 id="install-title">Add to your Home Screen</h2>
            <p>In Safari, tap the Share button, then choose <strong>Add to Home Screen</strong>. The app will open in its own window.</p>
            <button className="button button-primary" type="button" onClick={() => setOpen(false)}>Got it</button>
          </section>
        </div>
      )}
    </>
  );
}

function NavigationLink({ href, label, icon, mobile = false, onClick }: {
  href: string;
  label: string;
  icon: IconName;
  mobile?: boolean;
  onClick?: () => void;
}) {
  const pathname = usePathname();
  const normalized = pathname.replace(/\/$/, "") || "/";
  const active = normalized === href;
  const mobileLabels: Record<string, string> = {
    "/": "Home",
    "/eta": "ETA",
    "/cancellation": "Risk",
    "/support": "Support",
  };
  const visibleLabel = mobile ? mobileLabels[href] ?? label : label;
  return (
    <Link
      aria-label={visibleLabel}
      data-activity={"navigate_" + (href.replace(/^\/+|\/+$/g, "").replace(/\//g, "_") || "home")}
      aria-current={active ? "page" : undefined}
      className={"nav-link" + (active ? " nav-link-active" : "") + (mobile ? " nav-link-mobile" : "")}
      href={href}
      onClick={onClick}
      title={mobile ? undefined : label}
    >
      <Icon name={icon} size={19} />
      <span>{visibleLabel}</span>
    </Link>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const { connectionStatus, isOnline } = useAppContext();
  const [showSplash, setShowSplash] = useState(true);
  const [showRouteLoading, setShowRouteLoading] = useState(false);
  const [mascotNumber, setMascotNumber] = useState(1);
  const [moreOpen, setMoreOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);
  const [commandQuery, setCommandQuery] = useState("");
  const moreButtonRef = useRef<HTMLButtonElement | null>(null);
  const commandInputRef = useRef<HTMLInputElement | null>(null);
  const commandDialogRef = useRef<HTMLElement | null>(null);
  const routeLoadingTimer = useRef<number | null>(null);
  const pathname = usePathname().replace(/\/$/, "") || "/";
  const primaryMobile = navigation.slice(0, 4);
  const moreLinks = navigation.slice(4);
  const moreActive = moreLinks.some((item) => item.href === pathname);
  const activePage = navigation.find((item) => item.href === pathname) ?? navigation[0];
  const commandResults = navigation.filter((item) => item.label.toLowerCase().includes(commandQuery.trim().toLowerCase()));

  useEffect(() => {
    const timer = window.setTimeout(() => setShowSplash(false), 5_000);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    for (let number = 1; number <= 8; number += 1) {
      const image = new window.Image();
      image.src = withBasePath(`/mascots/mascot-${number}.webp`);
    }
  }, []);

  useEffect(() => {
    if (!showSplash && !showRouteLoading && connectionStatus !== "connecting") return;
    const interval = window.setInterval(() => {
      setMascotNumber((current) => (current === 8 ? 1 : current + 1));
    }, 400);
    return () => window.clearInterval(interval);
  }, [connectionStatus, showSplash, showRouteLoading]);

  useEffect(() => () => {
    if (routeLoadingTimer.current !== null) window.clearTimeout(routeLoadingTimer.current);
  }, []);

  const showRouteLoadingForClick = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const target = event.target;
    if (!(target instanceof Element)) return;
    const link = target.closest("a[href]");
    if (!(link instanceof HTMLAnchorElement) || link.target === "_blank" || link.hasAttribute("download")) return;

    const destination = new URL(link.href, window.location.href);
    if (destination.origin !== window.location.origin || destination.pathname === window.location.pathname) return;

    setMascotNumber(1);
    setShowRouteLoading(true);
    if (routeLoadingTimer.current !== null) window.clearTimeout(routeLoadingTimer.current);
    routeLoadingTimer.current = window.setTimeout(() => {
      setShowRouteLoading(false);
      routeLoadingTimer.current = null;
    }, 2_000);
  };

  useEffect(() => {
    if (!moreOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMoreOpen(false);
        moreButtonRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [moreOpen]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setCommandQuery("");
        setCommandOpen(true);
      } else if (event.key === "Escape") {
        setCommandOpen(false);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (!commandOpen) return;
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => commandInputRef.current?.focus());
    const onDialogKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setCommandOpen(false);
        return;
      }
      if (event.key !== "Tab" || !commandDialogRef.current) return;
      const focusable = Array.from(commandDialogRef.current.querySelectorAll<HTMLElement>("input, button, a[href]"));
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onDialogKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onDialogKeyDown);
      previousFocus?.focus();
    };
  }, [commandOpen]);

  return (
    <div className={"app-shell" + (sidebarCollapsed ? " sidebar-collapsed" : "")} onClickCapture={showRouteLoadingForClick}>
      <ActivityLogger />
      <a className="skip-link" href="#main-content">Skip to main content</a>
      {(showSplash || showRouteLoading) && (
        <div className="app-splash" role="status" aria-live="polite" aria-busy="true" aria-label={showSplash ? "Loading workspace" : "Opening selected page"}>
          <Image key={mascotNumber} className="splash-mascot" src={withBasePath(`/mascots/mascot-${mascotNumber}.webp`)} alt="" width={152} height={168} />
        </div>
      )}
      <aside className="desktop-sidebar">
        <Link className="brand-lockup" href="/" aria-label="Zomato Order Intelligence overview">
          <Image className="brand-icon" src={withBasePath("/brand/icon.webp")} alt="" width={42} height={42} priority />
          <span className="brand-copy"><strong>Zomato</strong><small>ORDER INTELLIGENCE</small></span>
        </Link>
        <div className="sidebar-title-row">
          <div className="sidebar-label">Workspace</div>
          <button className="sidebar-collapse" type="button" data-activity="toggle_sidebar" aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} aria-pressed={sidebarCollapsed} title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => setSidebarCollapsed((current) => !current)}>
            <Icon name="chevron" size={16} />
          </button>
        </div>
        <nav className="side-navigation" aria-label="Main navigation">
          {navigation.map((item) => <NavigationLink key={item.href} {...item} />)}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-status">
            {connectionStatus === "connecting" ? (
              <Image key={mascotNumber} className="connection-mascot" src={withBasePath(`/mascots/mascot-${mascotNumber}.webp`)} alt="" width={28} height={28} />
            ) : (
              <><span className={"status-dot status-" + connectionStatus} /><span><strong>{formatApiStatus(connectionStatus)}</strong><small>Backend connection</small></span></>
            )}
          </div>
          <p>Model signals, with people in the loop.</p>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <Link className="mobile-brand" href="/" aria-label="Zomato Order Intelligence overview">
            <Image className="mobile-brand-icon" src={withBasePath("/brand/icon.webp")} alt="" width={32} height={32} priority />
            <span className="mobile-brand-copy"><strong>Zomato</strong><small>Order Intelligence</small></span>
          </Link>
          <div className="topbar-context" aria-label={"Current page: " + activePage.label}>
            <span>Workspace</span>
            <strong>{activePage.label}</strong>
          </div>
          <button className="command-trigger" type="button" data-activity="open_page_search" onClick={() => { setCommandQuery(""); setCommandOpen(true); }} aria-label="Search pages and modules (Control or Command plus K)">
            <Icon name="search" size={16} /><span>Search pages and modules</span><kbd>Ctrl K</kbd>
          </button>
          <Link className={"connection-pill connection-" + connectionStatus} href="/settings" aria-label={"Backend status: " + formatApiStatus(connectionStatus)} title={connectionStatus === "connecting" ? undefined : "Backend status: " + formatApiStatus(connectionStatus)}>
            {connectionStatus === "connecting" ? (
              <Image key={mascotNumber} className="connection-mascot" src={withBasePath(`/mascots/mascot-${mascotNumber}.webp`)} alt="" width={28} height={28} />
            ) : (
              <><span className={"status-dot status-" + connectionStatus} /><span>{formatApiStatus(connectionStatus)}</span><span className="connection-detail">API</span></>
            )}
          </Link>
          <InstallAction />
          <ThemeButton />
        </header>
        {!isOnline && (
          <div className="offline-banner" role="status">
            <Icon name="wifi" size={17} />
            <span>You're offline. Saved pages remain available; live predictions and support need a connection.</span>
          </div>
        )}
        <main id="main-content" className="main-content">{children}</main>
        <footer className="app-footer">© 2026 Yash. All rights reserved.</footer>
      </div>

      <nav className="mobile-navigation" aria-label="Mobile navigation">
        {primaryMobile.map((item) => <NavigationLink key={item.href} {...item} mobile />)}
        <button ref={moreButtonRef} className={"nav-link nav-link-mobile more-trigger" + (moreOpen || moreActive ? " nav-link-active" : "")} type="button" data-activity="toggle_more_menu" aria-expanded={moreOpen} aria-controls="mobile-more-menu" onClick={() => setMoreOpen((open) => !open)}>
          <Icon name="plus" size={19} /><span>More</span>
        </button>
        {moreOpen && (
          <div id="mobile-more-menu" className="mobile-more-menu" aria-label="More navigation">
            {moreLinks.map((item) => <NavigationLink key={item.href} {...item} onClick={() => setMoreOpen(false)} />)}
          </div>
        )}
      </nav>
      {commandOpen && (
        <div className="command-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setCommandOpen(false);
        }}>
          <section ref={commandDialogRef} className="command-palette" role="dialog" aria-modal="true" aria-labelledby="command-title">
            <div className="command-search-row">
              <Icon name="search" size={19} />
              <label className="sr-only" id="command-title" htmlFor="command-search">Search existing pages</label>
              <input id="command-search" ref={commandInputRef} value={commandQuery} onChange={(event) => setCommandQuery(event.target.value)} placeholder="Jump to a page…" autoComplete="off" />
              <button className="command-close" type="button" onClick={() => setCommandOpen(false)} aria-label="Close page search"><kbd>Esc</kbd></button>
            </div>
            <div className="command-caption">Existing workspace pages</div>
            <nav className="command-results" aria-label="Search results">
              {commandResults.map((item) => (
                <Link className="command-result" href={item.href} key={item.href} onClick={() => setCommandOpen(false)}>
                  <span className="command-result-icon"><Icon name={item.icon} size={17} /></span>
                  <span>{item.label}</span>
                  <Icon className="command-result-arrow" name="arrow" size={15} />
                </Link>
              ))}
              {!commandResults.length && <p className="command-empty">No existing page matches “{commandQuery}”.</p>}
            </nav>
            <div className="command-footer"><span><kbd>Ctrl</kbd> <kbd>K</kbd> to search</span><span>Esc to close</span></div>
          </section>
        </div>
      )}
    </div>
  );
}
