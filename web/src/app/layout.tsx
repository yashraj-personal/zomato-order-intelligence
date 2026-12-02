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

const themeBootstrap = "(function(){try{var t=localStorage.getItem('zoi.theme');if(t==='dark'){document.documentElement.dataset.theme='dark';document.documentElement.style.colorScheme='dark'}}catch(e){}})();";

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
