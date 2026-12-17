import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

/**
 * Static build of the RMT laboratory.
 *
 * The app ships to GitHub Pages under /rmt-llm-research/lab/, so every asset
 * URL must be relative ("base: ./") — an absolute "/assets/..." would 404
 * under the project subpath.
 */
export default defineConfig({
  base: "./",
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "dist",
    target: "es2022",
    chunkSizeWarningLimit: 900,
  },
});
