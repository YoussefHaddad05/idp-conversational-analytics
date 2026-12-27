import type { NextConfig } from "next";

const backendUrl = (process.env.BACKEND_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  images: {
    unoptimized: true,
  },
  experimental: {
    proxyTimeout: 120_000,
    // Keep proxy body buffer above FastAPI's 10 MB cap so oversized uploads aren't truncated mid-stream and reach FastAPI for a 413 response.
    middlewareClientMaxBodySize: "25mb",
  },
  async rewrites() {
    return [
      {
        source: "/backend/:path*",
        destination: `${backendUrl}/:path*`,
      },
    ];
  },
};

export default nextConfig;
