/* Zeroberry Technical Report Interactivity
 * 1. Sticky left TOC active-section tracking (IntersectionObserver + scroll fallback)
 * 2. Wide-figure TOC collision hide (gracefully fades .left-toc when overlapping any .wide-figure)
 * 3. Mobile interactive sidenote toggles (tap superscript to expand/collapse inline)
 */

(function () {
  "use strict";

  const toc = document.querySelector(".left-toc");
  const tocLinks = Array.from(document.querySelectorAll(".left-toc a[href^='#']"));
  const wideFigures = Array.from(document.querySelectorAll(".wide-figure"));

  // =========================================================================
  // 1. Sticky Left TOC Active-Section Tracking
  // =========================================================================
  const trackedTargets = tocLinks
    .map((link) => {
      const id = link.getAttribute("href").slice(1);
      const el = document.getElementById(id);
      return el ? { id, el, link } : null;
    })
    .filter(Boolean);

  function setActiveToc(activeId) {
    tocLinks.forEach((link) => {
      const match = link.getAttribute("href") === `#${activeId}`;
      link.classList.toggle("is-active", match);
    });
  }

  function updateActiveOnScroll() {
    if (!trackedTargets.length) return;
    const offset = 130;
    let current = trackedTargets[0].id;
    for (const item of trackedTargets) {
      const rect = item.el.getBoundingClientRect();
      if (rect.top <= offset) {
        current = item.id;
      } else {
        break;
      }
    }
    setActiveToc(current);
  }

  // =========================================================================
  // 2. Wide-Figure TOC Collision Hide (matches Distill / Thinking Machines)
  // =========================================================================
  function updateTocOverlap() {
    if (!toc || !wideFigures.length) return;
    if (window.innerWidth <= 1040) {
      toc.classList.remove("toc-hidden");
      return;
    }
    const tocRect = toc.getBoundingClientRect();
    const pad = 16;
    const overlaps = wideFigures.some((fig) => {
      const r = fig.getBoundingClientRect();
      const verticalOverlap = r.top < tocRect.bottom + pad && r.bottom > tocRect.top - pad;
      const horizontalOverlap = r.left < tocRect.right + pad && r.right > tocRect.left - pad;
      return verticalOverlap && horizontalOverlap;
    });
    toc.classList.toggle("toc-hidden", overlaps);
  }

  let rafPending = false;
  function onScrollOrResize() {
    if (rafPending) return;
    rafPending = true;
    window.requestAnimationFrame(() => {
      rafPending = false;
      updateActiveOnScroll();
      updateTocOverlap();
    });
  }

  window.addEventListener("scroll", onScrollOrResize, { passive: true });
  window.addEventListener("resize", onScrollOrResize, { passive: true });
  updateActiveOnScroll();
  updateTocOverlap();

  // =========================================================================
  // 3. Mobile Interactive Sidenote Toggles
  // =========================================================================
  const sidenoteRefs = Array.from(document.querySelectorAll(".sidenote-ref"));
  sidenoteRefs.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (window.innerWidth > 1220) return;
      const targetId = btn.getAttribute("aria-controls");
      const note = targetId ? document.getElementById(targetId) : null;
      if (!note) return;
      const isOpen = note.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", String(isOpen));
    });
  });
})();
