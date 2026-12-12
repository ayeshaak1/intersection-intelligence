import { useEffect, useState } from "react";
import TimingLab from "./App";
import PerceptionApp from "./perception/Perception";

// Flagship: the Taiwan perception experience. Secondary: the Villahermosa timing lab (#/timing-lab).
export default function Root() {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener("hashchange", on); return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash.startsWith("#/timing-lab") ? <TimingLab /> : <PerceptionApp />;
}
