import tailwindcss from "@tailwindcss/vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { defineConfig } from "vitest/config";

export default defineConfig({
  base: "/pwa/",
  test: { css: { include: [/styles\.css/] } },
  resolve: { conditions: process.env.VITEST ? ["browser"] : undefined },
  plugins: [svelte(), tailwindcss()],
  server: {
    proxy: {
      "^/(ag-ui|api/schedules|api/push)(?:[/?]|$)": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on("proxyReq", (proxyReq, req) => {
            if (req.headers.origin === `http://${req.headers.host}`) {
              proxyReq.removeHeader("origin");
            }
          });
        },
      },
    },
  },
});
