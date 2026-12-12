import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Static build; relative base so dist/ works from any static host or sub-path.
export default defineConfig({ plugins: [react()], base: "./" });
