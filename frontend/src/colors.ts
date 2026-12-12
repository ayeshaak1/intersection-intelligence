export const C = {
  bg: "#0B1018", panel: "#151E2B", line: "#233044", text: "#E2E8F0", muted: "#7B8BA3",
  a: "#38BDF8", b: "#FBBF24", cross: "#F8FAFC", fail: "#F87171",
};
export const colorOf = (who: "a" | "b") => (who === "a" ? C.a : C.b);
