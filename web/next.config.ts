import type { NextConfig } from "next";

const isDevelopment = process.env.NODE_ENV === "development";
const isStaticExport = process.env.ZOI_STATIC_EXPORT === "1";
const fastApiOrigin = (process.env.FASTAPI_PROXY_ORIGIN ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  ...(isStaticExport ? { output: "export" as const } : {}),
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  trailingSlash: true,
  images: { unoptimized: true },
  env: process.env.VERCEL === "1" ? { VERCEL: "1" } : {},
  ...(isDevelopment ? {
    async rewrites() {
      return { beforeFiles: [{ source: "/api/:path*", destination: fastApiOrigin + "/:path*" }] };
    },
  } : {}),
};

export default nextConfig;
