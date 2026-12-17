/*
 * Main Application Entry Point
 */
import { initHeroScene } from "./scene3d.js";
import { initInteractions } from "./interactions.js";
import { initStudio } from "./studio.js";

document.addEventListener("DOMContentLoaded", () => {
  initInteractions();

  let heroScene = null;
  const stageEl = document.getElementById("hero-3d-canvas");
  if (stageEl) {
    try {
      heroScene = initHeroScene(stageEl);
    } catch (err) {
      stageEl.innerHTML =
        '<div style="padding:2rem;text-align:center;font-weight:700;">3D Buddy Stage ready in 2D paper fallback mode.</div>';
    }
  }

  initStudio(heroScene);
});
