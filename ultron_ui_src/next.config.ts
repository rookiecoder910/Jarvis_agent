import type { NextConfig } from "next";

// Static export: the Python app serves ./out locally and shows it in a native window.
const nextConfig: NextConfig = {
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
