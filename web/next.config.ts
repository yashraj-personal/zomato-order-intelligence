import type { NextConfig } from "next";

const isDevelopment = process.env.NODE_ENV === "development";
const fastApiOrigin = (process.env.FASTAPI_PROXY_ORIGIN ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  ...(isDevelopment ? {} : { output: "export" as const }),
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  trailingSlash: true,
  images: { unoptimized: true },
  ...(isDevelopment ? {
    async rewrites() {
      return [{ source: "/api/:path*", destination: fastApiOrigin + "/:path*" }];
    },
  } : {}),
};

export default nextConfig;
