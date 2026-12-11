import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const VIRTUAL_MODELS_ID = "virtual:local-models";
const RESOLVED_VIRTUAL_MODELS_ID = `\0${VIRTUAL_MODELS_ID}`;

function scanPublicModels(): string[] {
  const modelsDir = path.resolve(__dirname, "public", "models");
  if (!fs.existsSync(modelsDir)) {
    return [];
  }
  return fs
    .readdirSync(modelsDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.toLowerCase().endsWith(".vrm"))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b));
}

function localVrmModelsPlugin(): Plugin {
  return {
    name: "local-vrm-models",
    resolveId(id) {
      if (id === VIRTUAL_MODELS_ID) {
        return RESOLVED_VIRTUAL_MODELS_ID;
      }
      return null;
    },
    load(id) {
      if (id === RESOLVED_VIRTUAL_MODELS_ID) {
        const models = scanPublicModels();
        return `export const LOCAL_VRM_MODELS = ${JSON.stringify(models)};`;
      }
      return null;
    },
  };
}

export default defineConfig({
  plugins: [react(), localVrmModelsPlugin()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
      "/health": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
});
