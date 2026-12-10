import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { AppProviders } from "@/components/providers";
import { AppShell } from "@/components/app-shell";
import { withBasePath } from "@/lib/paths";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Zomato Order Intelligence", template: "%s · Zomato Order Intelligence" },
  description: "Delivery-time and cancellation predictions, policy-grounded support, and verified customer intelligence.",
  applicationName: "Zomato Order Intelligence",
  manifest: withBasePath("/manifest.webmanifest"),
  icons: {
    icon: [
      { url: withBasePath("/icons/favicon-32.png"), sizes: "32x32", type: "image/png" },
      { url: withBasePath("/icons/icon-192.png"), sizes: "192x192", type: "image/png" },
    ],
    apple: [{ url: withBasePath("/icons/apple-touch-icon.png"), sizes: "180x180", type: "image/png" }],
  },
  appleWebApp: { capable: true, title: "Zomato Order Intelligence", statusBarStyle: "default" },
};

export const viewport: Viewport = {
  themeColor: "#df1c2f",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

const themeBootstrap = "(function(){var d=document.documentElement;try{var t=localStorage.getItem('zoi.theme');if(t!=='dark'&&t!=='light'&&t!=='system'){t='light'}if(t==='system'){t=window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'}d.dataset.theme=t;d.style.colorScheme=t;if(localStorage.getItem('zoi.transparency')==='reduced'||window.matchMedia('(prefers-reduced-transparency: reduce)').matches){d.dataset.transparency='reduced'}}catch(e){}})();";

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en-IN" data-theme="light" suppressHydrationWarning>
      <head><script id="theme-bootstrap" dangerouslySetInnerHTML={{ __html: themeBootstrap }} /></head>
      <body>
        <AppProviders><AppShell>{children}</AppShell></AppProviders>
      </body>
    </html>
  );
}
