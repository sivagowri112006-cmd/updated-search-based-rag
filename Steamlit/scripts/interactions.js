/*
 * UI Motion, 3D Card Pointer Tilt, Draggable Stickers & Accessible Dialogs
 */
export function initInteractions() {
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  // 1. Mobile navigation drawer (Escape + outside click + focus restore)
  const navToggle = document.querySelector("[data-nav-toggle]");
  const navMenu = document.querySelector("[data-nav-menu]");
  if (navToggle && navMenu) {
    const closeNav = (restoreFocus = false) => {
      navMenu.classList.remove("is-open");
      navToggle.setAttribute("aria-expanded", "false");
      if (restoreFocus) navToggle.focus();
    };

    navToggle.addEventListener("click", () => {
      const open = navMenu.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", String(open));
    });

    navMenu.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => closeNav(false));
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && navMenu.classList.contains("is-open")) {
        closeNav(true);
      }
    });

    document.addEventListener("click", (e) => {
      if (
        navMenu.classList.contains("is-open") &&
        !navMenu.contains(e.target) &&
        !navToggle.contains(e.target)
      ) {
        closeNav(false);
      }
    });
  }

  // 2. Scroll reveal (fires once at ~15% into viewport)
  const revealNodes = document.querySelectorAll("[data-reveal]");
  if (prefersReduced || !("IntersectionObserver" in window)) {
    revealNodes.forEach((el) => el.classList.add("is-visible"));
  } else {
    const io = new IntersectionObserver(
      (entries, observer) => {
        entries.forEach((entry, idx) => {
          if (entry.isIntersecting) {
            entry.target.style.transitionDelay = `${Math.min(idx * 55, 220)}ms`;
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.15 }
    );
    revealNodes.forEach((el) => io.observe(el));
  }

  // 3. 3D Pointer Tilt on .card-3d (desktop fine pointer only, transform-only)
  if (!prefersReduced && finePointer) {
    document.querySelectorAll(".card-3d").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const rect = card.getBoundingClientRect();
        const px = (e.clientX - rect.left) / rect.width - 0.5;
        const py = (e.clientY - rect.top) / rect.height - 0.5;
        card.style.setProperty("--ry", `${(px * 9).toFixed(2)}deg`);
        card.style.setProperty("--rx", `${(-py * 9).toFixed(2)}deg`);
      });
      card.addEventListener("pointerleave", () => {
        card.style.setProperty("--ry", "0deg");
        card.style.setProperty("--rx", "0deg");
      });
    });
  }

  // 4. Draggable Stickers ("psst, drag the stickers") — pointer + keyboard arrows
  document.querySelectorAll("[data-sticker]").forEach((sticker, idx) => {
    const startRot = ((idx % 5) - 2) * 5;
    let tx = 0;
    let ty = 0;
    let startX = 0;
    let startY = 0;
    let dragging = false;

    sticker.style.setProperty("--rot", `${startRot}deg`);

    const applyTransform = (scale = 1) => {
      sticker.style.setProperty("--tx", `${tx}px`);
      sticker.style.setProperty("--ty", `${ty}px`);
      sticker.style.setProperty("--sc", String(scale));
    };

    sticker.addEventListener("pointerdown", (e) => {
      dragging = true;
      startX = e.clientX - tx;
      startY = e.clientY - ty;
      sticker.classList.add("is-dragging");
      sticker.setPointerCapture(e.pointerId);
      applyTransform(1.08);
    });

    sticker.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      tx = e.clientX - startX;
      ty = e.clientY - startY;
      applyTransform(1.08);
    });

    const stopDrag = () => {
      if (!dragging) return;
      dragging = false;
      sticker.classList.remove("is-dragging");
      applyTransform(1);
    };
    sticker.addEventListener("pointerup", stopDrag);
    sticker.addEventListener("pointercancel", stopDrag);

    // Keyboard accessibility: move sticker with arrow keys, reset with Enter/Space
    sticker.addEventListener("keydown", (e) => {
      const step = 12;
      if (e.key === "ArrowLeft") tx -= step;
      else if (e.key === "ArrowRight") tx += step;
      else if (e.key === "ArrowUp") ty -= step;
      else if (e.key === "ArrowDown") ty += step;
      else if (e.key === "Enter" || e.key === " ") {
        tx = 0;
        ty = 0;
      } else return;
      e.preventDefault();
      applyTransform(1);
    });
  });

  // 5. Accessible Modal Focus Trap (Nerd Knobs Dialog)
  const openBtn = document.querySelector("[data-open-knobs]");
  const dialog = document.querySelector("[data-knobs-dialog]");
  if (openBtn && dialog) {
    const closeBtns = dialog.querySelectorAll("[data-close-knobs]");
    let lastTrigger = null;

    const getFocusable = () =>
      Array.from(
        dialog.querySelectorAll(
          'button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )
      );

    const openDialog = () => {
      lastTrigger = document.activeElement;
      dialog.hidden = false;
      const focusables = getFocusable();
      if (focusables.length) focusables[0].focus();
    };

    const closeDialog = () => {
      dialog.hidden = true;
      if (lastTrigger && typeof lastTrigger.focus === "function") lastTrigger.focus();
    };

    openBtn.addEventListener("click", openDialog);
    closeBtns.forEach((btn) => btn.addEventListener("click", closeDialog));
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) closeDialog();
    });

    dialog.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeDialog();
        return;
      }
      if (e.key === "Tab") {
        const focusables = getFocusable();
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });
  }
}
